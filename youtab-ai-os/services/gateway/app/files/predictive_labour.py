# Adapted pure R4 numerical/feature module; canonical upload/Brain owns execution and authority.
"""labour_hours and EF1: booked hours per department, predicted from a unit's specification.

The data shape is the one a make-to-order plant exports (units mapping): a row per produced
unit with its delivery date, a long table of spec answers (unit, feature code, value) and the
booked hours (unit, department, hours, employee). Nothing here knows a plant's own codes: the
departments and features are whatever the confirmed mapping points at.

One model per department that books hours on at least half of the units, plus TOTAL, each with
the B7 recipe (time split on delivery date, train-mean baseline, split-conformal 80 % band).
Departments booking on fewer units are reported as sparse rather than modelled on zeros.

M4: per target the served model comes from predictive.tuned (ridge / boosted trees / naive, log
target or not, picked by an inner CV on the training slice only; one-hot with a min-frequency
threshold). It is judged on the same time-ordered test slice against the train mean and served
only when it beats it; otherwise the train mean is served with fallback_used. The least-squares
model of the B7 recipe is still trained and kept in the artifact (`linear_metrics`).
"""
from __future__ import annotations

import hashlib
import math
import random
from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction

from . import predictive_learning as learn, predictive_tabular as tabular, predictive_tuned as tuned
from .predictive_common import PredictiveRefusal, dec, month_index, prob, quantile, to_date, to_decimal

TOTAL = "TOTAL"
DEPT_MIN_SHARE = 0.5
MINIMUMS = {"labelled": 60, "calibration": 12, "test": 12}
#: EF1 compares the last N months of deliveries with the N months before them.
WINDOW_MONTHS = 6
RECIPE = tuned.RECIPE
#: a numeric feature needs answers on this share of the training units (owner study: 100 units)
PRESENT_SHARE = 0.45


def build(frame: dict, as_of: date) -> dict:
    units: dict[str, dict] = {}
    no_date = after = 0
    for row in frame.get("units", []):
        key = str(row.get("unit_id")).strip()
        day = to_date(row.get("time"))
        if day is None:
            no_date += 1
            continue
        if day > as_of:
            after += 1                       # not delivered yet on as_of: its hours are partial
        units[key] = {"t": day, "done": day <= as_of}
    specs: dict[str, dict[str, str]] = {}
    for row in frame.get("specifications", []):
        key = str(row.get("unit_id")).strip()
        code = row.get("feature_code")
        value = row.get("feature_value")
        if value is None or str(value).strip() == "":
            value = row.get("feature_value_alt")
        if code is None or value is None or str(value).strip() == "":
            continue
        specs.setdefault(key, {}).setdefault(str(code).strip(), str(value).strip())
    hours: dict[str, dict[str, float]] = {}
    staff: dict[str, dict[str, set]] = {}
    for row in frame.get("hours", []):
        key = str(row.get("unit_id")).strip()
        dept = str(row.get("department")).strip()
        amount = to_decimal(row.get("hours"))
        if amount is None:
            continue
        hours.setdefault(key, {})[dept] = hours.get(key, {}).get(dept, 0.0) + float(amount)
        if row.get("employee") is not None:
            staff.setdefault(key, {}).setdefault(dept, set()).add(str(row["employee"]))
    codes = sorted({code for answers in specs.values() for code in answers})
    labelled, live = [], []
    for key in sorted(units):
        base = {"_entity": key, "_id": key, "_t": units[key]["t"]}
        base.update({f"f:{code}": specs.get(key, {}).get(code) for code in codes})
        booked = hours.get(key, {})
        if units[key]["done"] and booked:
            # sorted lists, not sets: the rows are hashed into the model version
            labelled.append(dict(base, _hours=booked,
                                 _staff={d: sorted(v) for d, v in staff.get(key, {}).items()}))
        elif key in specs:
            live.append(dict(base, _hours_so_far=booked))
    departments = sorted({d for row in labelled for d in row["_hours"]})
    support = {d: sum(1 for row in labelled if row["_hours"].get(d, 0) > 0) for d in departments}
    modelled = [d for d in departments if labelled and support[d] / len(labelled) >= DEPT_MIN_SHARE]
    counts = {"units": len(units), "labelled": len(labelled), "live": len(live),
              "no_date": no_date, "after_as_of": after, "features": len(codes),
              "departments": len(departments)}
    return {"labelled": labelled, "live": live, "candidates": codes, "counts": counts,
            "departments": departments, "modelled": modelled, "support": support}


def _target_rows(labelled: list[dict], target: str) -> list[dict]:
    out = []
    for row in labelled:
        y = sum(row["_hours"].values()) if target == TOTAL else row["_hours"].get(target, 0.0)
        out.append({k: v for k, v in row.items() if not k.startswith("_hours") and k != "_staff"}
                   | {"y": y})
    return out


def train(built: dict) -> dict:
    learn.require(built["counts"], {"labelled": MINIMUMS["labelled"]})
    targets: dict[str, dict] = {}
    for target in [TOTAL] + built["modelled"]:
        rows = _target_rows(built["labelled"], target)
        try:
            train_rows, _, _ = learn.time_split(rows)
            prepared = tabular.prepare(train_rows, built["candidates"])
            encoded = [tabular.encode(row, prepared) for row in rows]
            mean = sum(r["y"] for r in train_rows) / len(train_rows)
            trained = learn.train_regressor(encoded, sorted(prepared), MINIMUMS,
                                            dict(built["counts"]), lambda _r, _p: mean,
                                            "train_mean", floor=0.0)
        except PredictiveRefusal as refusal:
            targets[target] = {"refusal": refusal.as_dict()}
            continue
        trained["prepared"] = prepared
        _add_tuned(trained, rows, built["candidates"])
        trained["held_out"] = _held_out(trained, encoded, rows)
        targets[target] = trained
    total = targets[TOTAL]
    if "refusal" in total:
        raise PredictiveRefusal(total["refusal"]["code"], total["refusal"]["reason_code"],
                                params=total["refusal"]["params"], counts=built["counts"])
    sparse = [{"department": d, "units_with_hours": str(built["support"][d])}
              for d in built["departments"] if d not in built["modelled"]]
    return {"task": "regression_per_department", "targets": targets, "sparse_departments": sparse,
            "metrics": total["metrics"], "beats_baseline": total["beats_baseline"],
            "counts": total["counts"], "calibration": {"method": "aci_quantile_tracking", "recipe": learn.ACI_RECIPE},
            "unit": "hours"}


def _add_tuned(trained: dict, rows: list[dict], candidates: list[str]) -> None:
    """Fit the tuned model on the training slice, calibrate it on the calibration slice and
    judge it on the test slice against the same train-mean baseline. It becomes the served model;
    `beats_baseline` and `metrics` then describe it (the linear ones stay as linear_*)."""
    train_rows, calib, test = learn.time_split(rows)
    keys = [f"f:{c}" for c in candidates]
    num, cat = tuned.split_features(train_rows, keys, max(1, int(PRESENT_SHARE * len(train_rows))))
    model = tuned.fit_select(train_rows, num, cat, floor=0.0)
    in_time = [float(r["y"] - p) for r, p in zip(calib, tuned.predict(model, calib))]
    guesses = [float(p) for p in tuned.predict(model, test)]
    actual = [float(r["y"]) for r in test]
    band = learn.aci_band([learn.events(r, res) for r, res in zip(calib, in_time)],
                          [learn.events(r, y - p) for r, y, p in zip(test, actual, guesses)])
    cal = dict(learn.band_fields(band), residuals=sorted(in_time))
    base = trained["baseline"]["train_mean"]
    model_mae, base_mae = learn.mae(actual, guesses), learn.mae(actual, [base] * len(actual))
    trained["linear_metrics"], trained["linear_beats_baseline"] = trained["metrics"], trained["beats_baseline"]
    model_mape, zeros = learn.mape(actual, guesses)
    base_mape, _ = learn.mape(actual, [base] * len(actual))
    trained["metrics"] = [
        {"name": "mae", "value": dec(model_mae, 4), "baseline": dec(base_mae, 4)},
        {"name": "mape", "value": dec(model_mape, 4), "baseline": dec(base_mape, 4),
         "excluded_zero_actuals": str(zeros)},
        {"name": "interval_80_coverage", "value": learn.served_coverage(band), "baseline": "0.8000"}]
    trained["beats_baseline"] = model.get("choice") != "naive" and model_mae < base_mae
    trained["tuned"] = {"model": model, "calibration": cal, "choice": model["choice"],
                        "features": {"numeric": str(len(num)), "categorical": str(len(cat))}}


def _served(target: dict, rows: list[dict], encoded: list[dict]) -> list[float | None]:
    if "tuned" in target:
        return [float(v) for v in tuned.predict(target["tuned"]["model"], rows)]
    model = learn.fitted(target)
    out = []
    for row in encoded:
        scored = learn.score_row(model, row)
        out.append(None if scored is None else max(scored[0], 0.0))
    return out


def _held_out(trained: dict, encoded: list[dict], rows: list[dict] | None = None) -> dict:
    """Actual vs expected on the test slice (the latest deliveries, never fitted on)."""
    _, _, test = learn.time_split(encoded)
    raw_test = learn.time_split(rows)[2] if rows is not None else test
    pairs = []
    for row, value in zip(test, _served(trained, raw_test, test)):
        if value is not None:
            pairs.append((row["y"], value, row["_t"]))
    if not pairs:
        return {"n": "0"}
    actual = sum(a for a, _, _ in pairs)
    expected = sum(p for _, p, _ in pairs)
    above = sum(1 for a, p, _ in pairs if a > p)
    return {"n": str(len(pairs)), "actual_hours": dec(actual, 2), "expected_hours": dec(expected, 2),
            "excess_hours": dec(actual - expected, 2), "share_above_expected": prob(above / len(pairs)),
            "from": min(t for _, _, t in pairs).isoformat(), "to": max(t for _, _, t in pairs).isoformat()}


def _point(target: dict, row: dict) -> tuple[float, list[dict], dict | None, bool]:
    if not target["beats_baseline"]:
        return (target["baseline"]["train_mean"],
                [{"code": "BASELINE_SERVED", "params": {"baseline": "train_mean"}}], None, True)
    if "tuned" in target:
        model = target["tuned"]["model"]
        point = float(tuned.predict(model, [row])[0])
        cal = target["tuned"]["calibration"]
        interval = {"p10": dec(max(point + cal["q10"], 0.0), 2), "p50": dec(max(point + cal["q50"], 0.0), 2),
                    "p90": dec(max(point + cal["q90"], 0.0), 2)}
        weights = model.get("weights") or {model["choice"]: 1.0}
        explanation = [{"code": "MODEL_SERVED", "params": {
            "model": model["choice"], "recipe": model["recipe"],
            "weights": {c: dec(w, 4) for c, w in sorted(weights.items())}}}]
        return point, explanation + tuned.explain(model, row, "hours"), interval, False
    encoded = tabular.encode(row, target["prepared"])
    model = learn.fitted(target)
    scored = learn.score_row(model, encoded)
    if scored is None:
        return (target["baseline"]["train_mean"],
                [{"code": "BASELINE_SERVED", "params": {"baseline": "train_mean",
                                                        "reason_code": "UNSEEN_CATEGORY"}}], None, True)
    point = max(scored[0], 0.0)
    cal = target["calibration"]
    interval = {"p10": dec(max(point + cal["q10"], 0.0), 2), "p50": dec(max(point + cal["q50"], 0.0), 2),
                "p90": dec(max(point + cal["q90"], 0.0), 2)}
    return point, learn.explain(model, scored[1], target["design_means"], encoded, "hours"), interval, False


def target_coverage(target: dict) -> dict:
    """M11: the stored holdout coverage of one target's served band (tuned or linear)."""
    cal = target["tuned"]["calibration"] if "tuned" in target else target.get("calibration") or {}
    return learn.stored_coverage(target, calibration=cal)


def score(artifact: dict, rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        departments = []
        for name in sorted(artifact["targets"]):
            target = artifact["targets"][name]
            if name == TOTAL or "refusal" in target:
                continue
            point, explanation, interval, fallback = _point(target, row)
            entry = {"department": name, "value": dec(point, 2), "unit": "hours",
                     "fallback_used": fallback, "explanation": explanation}
            if interval:
                entry["interval"] = interval
                entry["coverage"] = target_coverage(target)
            departments.append(entry)
        point, explanation, interval, fallback = _point(artifact["targets"][TOTAL], row)
        entry = {"entity_id": row["_entity"], "value": dec(point, 2), "unit": "hours",
                 "fallback_used": fallback, "explanation": explanation, "departments": departments}
        if interval:
            entry["interval"] = interval
        actual = row.get("_hours") or row.get("_hours_so_far")
        if actual:
            entry["context"] = {"booked_hours": dec(sum(actual.values()), 2),
                                "complete": "_hours" in row}
        out.append(entry)
    return out


# ── EF1: department efficiency and capacity ─────────────────────────────────────────────────

def _window(rows: list[dict], first: int, last: int) -> list[dict]:
    return [row for row in rows if first <= month_index(row["_t"]) <= last]


def capacity(built: dict, as_of: date) -> dict:
    """Per department, last WINDOW_MONTHS of deliveries vs the WINDOW_MONTHS before."""
    end = month_index(as_of)
    recent = _window(built["labelled"], end - WINDOW_MONTHS + 1, end)
    prior = _window(built["labelled"], end - 2 * WINDOW_MONTHS + 1, end - WINDOW_MONTHS)
    out = {}
    for dept in built["departments"]:
        def stats(rows):
            booked = [row["_hours"].get(dept, 0.0) for row in rows]
            people = set()
            for row in rows:
                people |= set(row["_staff"].get(dept, ()))
            total = sum(booked)
            return {"units": len(rows), "booking_units": sum(1 for b in booked if b > 0),
                    "hours": total, "per_unit": total / len(rows) if rows else None,
                    "employees": len(people),
                    "per_employee_month": total / len(people) / WINDOW_MONTHS if people else None}
        out[dept] = {"recent": stats(recent), "prior": stats(prior)}
    return {"window_months": WINDOW_MONTHS, "recent_from": _label(end - WINDOW_MONTHS + 1),
            "recent_to": _label(end), "prior_from": _label(end - 2 * WINDOW_MONTHS + 1),
            "prior_to": _label(end - WINDOW_MONTHS), "departments": out}


def _label(index: int) -> str:
    return f"{index // 12:04d}-{index % 12 + 1:02d}"


def capacity_view(cap: dict) -> dict:
    """capacity() with every number as a Decimal string, for the result."""
    def view(stats):
        return {"units": str(stats["units"]), "booking_units": str(stats["booking_units"]),
                "hours": dec(stats["hours"], 2),
                "hours_per_unit": dec(stats["per_unit"], 2),
                "employees": str(stats["employees"]),
                "hours_per_employee_month": dec(stats["per_employee_month"], 2), "unit": "hours"}
    return {k: v for k, v in cap.items() if k != "departments"} | {
        "departments": {d: {"recent": view(s["recent"]), "prior": view(s["prior"])}
                        for d, s in sorted(cap["departments"].items())}}


# ── C3: departments ranked over a period ────────────────────────────────────────────────────

RANK_METRICS = {"units_per_hour": "units/hour", "hours_per_unit": "hours/unit",
                "hours_vs_expected": "ratio", "hours_per_employee_month": "hours/employee-month"}


def _expected(target: dict, rows: list[dict]) -> list[float] | None:
    """The served model's hours for these rows; None when the department serves its baseline."""
    if "refusal" in target or not target.get("beats_baseline"):
        return None
    if "tuned" in target:
        return [max(float(v), 0.0) for v in tuned.predict(target["tuned"]["model"], rows)]
    return [_point(target, row)[0] for row in rows]


def department_period(built: dict, artifact: dict, start: date, end: date, months: int) -> dict:
    """Per department over the delivered units with start <= delivery <= end: hours, units,
    employees and, where the department's model beats its baseline, the served expectation.
    Units in the model's test slice are counted apart (held-out) from the ones it was fit on."""
    rows = [row for row in built["labelled"] if start <= row["_t"] <= end]
    test_ids = {row["_id"] for row in learn.time_split(_target_rows(built["labelled"], TOTAL))[2]}
    out = {}
    for dept in built["departments"]:
        booking = [row for row in rows if row["_hours"].get(dept, 0.0) > 0]
        hours = sum(row["_hours"].get(dept, 0.0) for row in rows)
        people = set()
        for row in rows:
            people |= set(row["_staff"].get(dept, ()))
        stats = {"units": len(booking), "hours": hours, "employees": len(people), "months": months}
        target = artifact["targets"].get(dept)
        if target is None:
            stats["expected"] = {"status": "NOT_MODELLED"}
        elif "refusal" in target:
            stats["expected"] = {"status": "MODEL_REFUSED",
                                 "reason_code": target["refusal"].get("reason_code")}
        else:
            expected = _expected(target, rows) if rows else []
            if expected is None:
                stats["expected"] = {"status": "BASELINE_SERVED"}
            else:
                stats["expected"] = {"status": "ok", "hours": sum(expected),
                                     "units": len(rows),
                                     "held_out_units": sum(1 for r in rows if r["_id"] in test_ids),
                                     "in_sample_units": sum(1 for r in rows if r["_id"] not in test_ids)}
        out[dept] = stats
    return {"departments": out, "delivered_units": len(rows)}


# ── C7: total predicted hours over open units ───────────────────────────────────────────────

#: the band of a total: 80 % like the per-unit band
SUM_LEVEL = (0.1, 0.9)
#: up to this many units the total's error is bootstrapped; above it the normal limit is used
SUM_BOOTSTRAP_MAX_UNITS = 200
SUM_DRAWS = 4000


def served_residuals(target: dict) -> list[float] | None:
    """Calibration-slice residuals (actual - prediction) of the model this target serves; None
    when the target serves its train-mean baseline (no calibrated band then)."""
    if not target.get("beats_baseline"):
        return None
    if "tuned" in target:
        return target["tuned"]["calibration"].get("residuals")
    return (target.get("calibration") or {}).get("residuals")


def calibration_shift_sd(built: dict, target_name: str, target: dict) -> float:
    """Spread (sample sd) of the month means of the served model's calibration-slice residuals.
    Units delivered in the same weeks share part of their error (mix, staffing, a new routing);
    an open batch is such a group, so its total moves by n * shift together (C7 repair 1: on
    the owner holdout the independent-error band under-covered time-contiguous batches)."""
    calib = learn.time_split(_target_rows(built.get("labelled", []), target_name))[1]
    months: dict[str, list[float]] = {}
    for row in calib:
        point = _point(target, row)[0]
        months.setdefault(row["_t"].strftime("%Y-%m"), []).append(float(row["y"]) - point)
    means = [sum(v) / len(v) for v in months.values()]
    if len(means) < 2:
        return 0.0
    centre = sum(means) / len(means)
    return math.sqrt(sum((m - centre) ** 2 for m in means) / (len(means) - 1))


def sum_band(residuals: list[float], points: list[float], seed: str, shift_sd: float = 0.0) -> dict:
    """Band for the SUM of n predictions (not the sum of the per-unit bounds).

    The per-unit split-conformal band is point + q10 .. point + q90 of the calibration residuals.
    Adding those bounds over n units assumes every unit misses in the same direction at once, so
    the band grows like n and covers far more than 80 %. Here the total error is the sum of n
    errors: for n <= SUM_BOOTSTRAP_MAX_UNITS it is drawn SUM_DRAWS times as the sum of n
    calibration residuals taken with replacement (seeded, so the result is reproducible); above
    that the normal limit is used. The calibration mean itself is uncertain (m residuals), and
    that error is shared by all n units, so each draw also adds n * e with e ~ N(0, sd/sqrt(m)):
    total error variance n*sd^2 + n^2*sd^2/m. Without that term the band under-covers once n is
    not small against m. The band grows like sqrt(n) for n << m and like n beyond. `shift_sd`
    (calibration_shift_sd) adds a shift shared by the whole batch: n * N(0, shift_sd).
    Assumption: errors are exchangeable and independent across units; the owner holdout check
    (evidence/predictive/eval/labour_sum_coverage.json) measures how far that holds."""
    n = len(points)
    total = sum(points)
    if n == 0 or not residuals:
        return {"point": total, "low": None, "mid": None, "high": None, "n": n, "method": None}
    if n <= SUM_BOOTSTRAP_MAX_UNITS:
        rng = random.Random(int(hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12], 16))
        m = len(residuals)
        mean = sum(residuals) / m
        shared = math.sqrt(sum((r - mean) ** 2 for r in residuals) / max(m - 1, 1)) / math.sqrt(m)
        draws = sorted(sum(residuals[rng.randrange(m)] for _ in range(n)) + n * rng.gauss(0.0, shared)
                       + n * rng.gauss(0.0, shift_sd) for _ in range(SUM_DRAWS))
        low, mid, high = (quantile(draws, SUM_LEVEL[0]), quantile(draws, 0.5),
                          quantile(draws, SUM_LEVEL[1]))
        method = "residual_sum_bootstrap"
    else:
        mean = sum(residuals) / len(residuals)
        sd = math.sqrt(sum((r - mean) ** 2 for r in residuals) / max(len(residuals) - 1, 1))
        spread = 1.2815515655446004 * math.sqrt(sd * sd * (n + n * n / len(residuals))
                                                 + n * n * shift_sd * shift_sd)
        low, mid, high = n * mean - spread, n * mean, n * mean + spread
        method = "residual_sum_normal"
    return {"point": total, "low": max(total + low, 0.0), "mid": max(total + mid, 0.0),
            "high": max(total + high, 0.0), "n": n, "method": method}


def open_total(built: dict, artifact: dict, target_name: str, rows: list[dict], seed: str) -> dict:
    """Total predicted hours of `target_name` (TOTAL or a department) over `rows`."""
    target = artifact["targets"][target_name]
    points, fallback, low, high = [], False, 0.0, 0.0
    for row in rows:
        point, _, interval, served_baseline = _point(target, row)
        points.append(point)
        fallback = fallback or served_baseline
        if interval:
            low, high = low + float(interval["p10"]), high + float(interval["p90"])
    residuals = None if fallback else served_residuals(target)
    shift = calibration_shift_sd(built, target_name, target) if residuals else 0.0
    band = sum_band(residuals or [], points, f"{artifact['model_version']}|{target_name}|{seed}", shift)
    booked = sum(sum((row.get("_hours_so_far") or {}).values()) if target_name == TOTAL
                 else (row.get("_hours_so_far") or {}).get(target_name, 0.0) for row in rows)
    return {"band": band, "fallback_used": fallback, "booked_so_far": booked,
            "calibration_residuals": len(residuals or []), "shift_sd": shift,
            "unit_bounds_sum": None if fallback or not residuals else (low, high)}


# ── P3: booked hours as a time series (forecast_series(series="labour_hours")) ─────────────────
#
# The per-unit model above predicts the hours of a SPECIFIED unit. With no open units there is
# nothing to score, so a forecast question ("labour hours per department next quarter") used to
# get "0 predictions". This is the plain time-series answer on the same mapped data: the hours a
# department (or TOTAL) books on the units delivered in each month / quarter, projected forward.
# Deterministic closed-form candidates, judged by a rolling-origin backtest on the history only.

SERIES_RECIPE = "labour_series_v3"
SERIES_CANDIDATES = ("train_mean", "recent_mean", "linear_trend", "seasonal_naive")
#: periods before the first backtest origin
SERIES_MIN_TRAIN = {"month": 9, "quarter": 3}
#: backtest residuals a forecast step needs before it is served (else the period is skipped)
SERIES_MIN_RESIDUALS = {"month": 6, "quarter": 4}
#: unobserved periods allowed between the last observed period and the first forecast period
SERIES_MAX_GAP = {"month": 6, "quarter": 2}
SERIES_RECENT = {"month": 12, "quarter": 4}
SERIES_SEASON = {"month": 12, "quarter": 4}
#: share of units without a delivery date, or delivered without any booked hours, that is refused
SERIES_MISSING_SHARE = 0.10


def series_points(frame: dict, as_of: date) -> dict:
    """Delivered units (delivery date <= as_of) with their booked hours per department."""
    units: dict[str, date] = {}
    scheduled: list[tuple[str, date]] = []
    no_date = after = 0
    for row in frame.get("units", []):
        key = str(row.get("unit_id")).strip()
        day = to_date(row.get("time"))
        if day is None:
            no_date += 1
            continue
        if day > as_of:
            after += 1                   # planned / scheduled: due after as_of, its hours are not history
            scheduled.append((key, day))
            continue
        units[key] = day
    hours: dict[str, dict[str, float]] = {}
    for row in frame.get("hours", []):
        key = str(row.get("unit_id")).strip()
        amount = to_decimal(row.get("hours"))
        if key not in units or amount is None:
            continue
        dept = str(row.get("department")).strip()
        hours.setdefault(key, {})[dept] = hours.get(key, {}).get(dept, 0.0) + float(amount)
    rows = [{"unit": key, "t": units[key], "hours": hours[key]} for key in sorted(units) if key in hours]
    departments = sorted({d for row in rows for d in row["hours"]})
    support = {d: sum(1 for row in rows if row["hours"].get(d, 0) > 0) for d in departments}
    counts = {"units": len(frame.get("units", [])), "delivered": len(units), "with_hours": len(rows),
              "without_hours": len(units) - len(rows), "no_date": no_date, "after_as_of": after}
    return {"rows": rows, "departments": departments, "support": support, "counts": counts,
            "scheduled": sorted(scheduled, key=lambda kv: (kv[1], kv[0]))}


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def series_candidate(name: str, y: list[float], step: int, granularity: str) -> float | None:
    """Forecast y[len(y) - 1 + step] from y with one closed-form candidate (None: not defined)."""
    n = len(y)
    if n == 0:
        return None
    if name == "train_mean":
        return _mean(y)
    if name == "recent_mean":
        return _mean(y[-SERIES_RECENT[granularity]:])
    if name == "linear_trend":
        if n < 3:
            return None
        xbar = (n - 1) / 2
        ybar = _mean(y)
        sxx = sum((i - xbar) ** 2 for i in range(n))
        slope = sum((i - xbar) * (v - ybar) for i, v in enumerate(y)) / sxx
        return ybar + slope * (n - 1 + step - xbar)
    if name == "seasonal_naive":
        season = SERIES_SEASON[granularity]
        target = n - 1 + step
        back = target - season * math.ceil(step / season)
        return y[back] if 0 <= back < n else None
    raise ValueError(name)


def series_forecast(y: list[float], steps: list[int], granularity: str,
                    select_steps: list[int] | None = None) -> dict:
    """Rolling-origin backtest of every candidate, the served candidate (lowest pooled MAE over
    `select_steps`, the longest horizon of the series, so the pick does not move with the horizon
    asked; ties go to the simpler one), its point per asked step and an 80 % band from its own
    backtest residuals at that step (empirical P10/P90). Steps with too few residuals are
    returned in `beyond`, never extrapolated."""
    n, low = len(y), SERIES_MIN_TRAIN[granularity]
    need = SERIES_MIN_RESIDUALS[granularity]
    asked = list(steps)
    steps = sorted(set(select_steps or []) | set(asked))
    servable = [s for s in steps if n - s - low + 1 >= need]
    # seasonal-naive needs a full season before the first origin: the backtest starts there for
    # every candidate when that serves the same steps, else at SERIES_MIN_TRAIN without it
    season = max(low, SERIES_SEASON[granularity])
    if servable and all(n - s - season + 1 >= need for s in servable):
        low = season
    beyond = [s for s in steps if s not in servable]
    residuals: dict[str, dict[int, list[float]]] = {}
    for name in SERIES_CANDIDATES:
        per: dict[int, list[float]] = {}
        for s in servable:
            out = []
            for origin in range(low, n - s + 1):
                guess = series_candidate(name, y[:origin], s, granularity)
                if guess is None:
                    out = None
                    break
                out.append(y[origin - 1 + s] - guess)
            if out is None:
                per = None
                break
            per[s] = out
        if per is not None and servable:
            residuals[name] = per
    scores = {name: _mean([abs(r) for s in servable for r in per[s]]) for name, per in residuals.items()}
    served = min(SERIES_CANDIDATES, key=lambda name: (scores.get(name, math.inf),
                                                     SERIES_CANDIDATES.index(name))) if scores else None
    points = {}
    for s in [s for s in asked if s in servable]:
        point = series_candidate(served, y, s, granularity)
        res = sorted(residuals[served][s])
        points[s] = {"p50": max(point, 0.0), "p10": max(point + quantile(res, 0.1), 0.0),
                     "p90": max(point + quantile(res, 0.9), 0.0), "residuals": len(res)}
    pooled = [r for s in servable for r in (residuals.get(served) or {}).get(s, [])]
    beyond = [s for s in asked if s not in servable]
    return {"served": served, "scores": scores, "points": points, "beyond": beyond,
            "residuals": len(pooled), "origins": max(0, n - (min(servable) if servable else n) - low + 1)}


# ── P3 (d): scheduled units x hours per unit ────────────────────────────────────────────────────
#
# When the mapped units table holds units due after as_of (planned / scheduled deliveries), the
# hours of a period are the sum, over its scheduled units, of an hours-per-unit estimate fitted on
# the delivered units before it. The volume then comes from the schedule, not from the history.

SCHEDULE_CANDIDATES = ("unit_mean", "unit_recent_mean", "unit_trend")
SCHEDULE_RECENT_DAYS = 365
SCHEDULE_TREND_MIN_UNITS = 20
#: P3 round 3: the scheduled-basis band is split-conformal on |standardised backtest residual|
SCHEDULE_BAND_LEVEL = Fraction(4, 5)
#: residuals one step needs for its own conformal quantile: from 9 on, the rank ceil(0.8 (m + 1))
#: is below the sample maximum; with fewer, the step uses the residuals pooled over the selected steps
SCHEDULE_CONFORMAL_MIN_STEP = 9


def conformal_radius(scores: list[float]) -> tuple[float, int]:
    """Split-conformal radius of a central 80 % band: the ceil(0.8 (m + 1))-th smallest |score|
    of m calibration scores (capped at the largest), and that rank."""
    ranked = sorted(abs(v) for v in scores)
    rank = min(math.ceil(SCHEDULE_BAND_LEVEL * (len(ranked) + 1)), len(ranked))
    return ranked[rank - 1], rank


def period_actual(frame: dict, start: date, end: date, department: str) -> dict:
    """P3 (1b): the exact booked hours (Decimal, no rounding) of the units delivered start..end
    (both inclusive), TOTAL or one department; read, never estimated."""
    units = set()
    for row in frame.get("units", []):
        day = to_date(row.get("time"))
        if day is not None and start <= day <= end:
            units.add(str(row.get("unit_id")).strip())
    total, booked = Decimal("0"), set()
    for row in frame.get("hours", []):
        key = str(row.get("unit_id")).strip()
        amount = to_decimal(row.get("hours"))
        if key not in units or amount is None:
            continue
        if department != TOTAL and str(row.get("department")).strip() != department:
            continue
        total += amount
        booked.add(key)
    return {"hours": total, "units": len(units), "units_with_hours": len(booked)}


def _unit_estimator(name: str, hist: list[tuple[date, float]]):
    """hours-per-unit estimator fitted on (delivery date, hours) of delivered units: a function of
    the scheduled unit's delivery date, or None when the candidate is not defined."""
    if not hist:
        return None
    hours = [h for _, h in hist]
    if name == "unit_mean":
        value = _mean(hours)
        return lambda day: value
    if name == "unit_recent_mean":
        newest = max(d for d, _ in hist)
        recent = [h for d, h in hist if d > newest - timedelta(days=SCHEDULE_RECENT_DAYS)] or hours
        value = _mean(recent)
        return lambda day: value
    if name == "unit_trend":
        if len(hist) < SCHEDULE_TREND_MIN_UNITS:
            return None
        xs = [d.toordinal() for d, _ in hist]
        xbar, ybar = _mean(xs), _mean(hours)
        sxx = sum((x - xbar) ** 2 for x in xs)
        if sxx == 0:
            return None
        slope = sum((x - xbar) * (h - ybar) for x, h in zip(xs, hours)) / sxx
        return lambda day: ybar + slope * (day.toordinal() - xbar)
    raise ValueError(name)


def schedule_forecast(periods_units: list[list[tuple[date, float]]], steps: list[int], granularity: str,
                      select_steps: list[int], scheduled: dict[int, list[date]],
                      prior_units: list[tuple[date, float]] = ()) -> dict:
    """Backtest of the hours-per-unit candidates with the units actually delivered in each target
    period as the 'scheduled' input (a perfect schedule), rolling origin as series_forecast. The
    pick is the lowest pooled period-total MAE over `select_steps`; ties go to the simpler one. The
    band of a period with c units is split-conformal (P3 round 3): point +/- sqrt(c) x r, r the
    ceil(0.8 (m + 1))-th smallest |standardised residual| (actual - predicted) / sqrt(c) of the m
    backtest residuals at that step (pooled over the selected steps when the step has fewer than
    SCHEDULE_CONFORMAL_MIN_STEP). The backtest only sees periods up to as_of, so the band is
    calibrated on history before the forecast; the p50 is the point itself. Asked steps without scheduled units or with too
    few residuals are returned in `beyond`. `prior_units` (the units of the dropped first period:
    their hours are whole, only that period's total may be cut) join every estimator fit."""
    prior = list(prior_units)
    n, low = len(periods_units), SERIES_MIN_TRAIN[granularity]
    need = SERIES_MIN_RESIDUALS[granularity]
    every = sorted(set(select_steps) | set(steps))
    errors: dict[str, dict[int, list[tuple[float, int]]]] = {}
    for name in SCHEDULE_CANDIDATES:
        per: dict[int, list[tuple[float, int]]] | None = {}
        fitted: dict[int, object] = {}
        for s in every:
            out = []
            for origin in range(low, n - s + 1):
                target = periods_units[origin - 1 + s]
                if not target:
                    continue
                if origin not in fitted:
                    fitted[origin] = _unit_estimator(name, prior + [u for p in periods_units[:origin] for u in p])
                est = fitted[origin]
                if est is None:
                    per = None
                    break
                predicted = sum(est(d) for d, _ in target)
                out.append((sum(h for _, h in target) - predicted, len(target)))
            if per is None:
                break
            per[s] = out
        if per is not None:
            errors[name] = per
    servable = [s for s in every if all(len(per.get(s, [])) >= need for per in errors.values())] if errors else []
    chosen = [s for s in select_steps if s in servable] or [s for s in steps if s in servable]
    scores = {name: _mean([abs(e) for s in chosen for e, _ in per[s]]) for name, per in errors.items()} if chosen else {}
    served = min(SCHEDULE_CANDIDATES, key=lambda name: (scores.get(name, math.inf),
                                                       SCHEDULE_CANDIDATES.index(name))) if scores else None
    points, beyond = {}, []
    if served is not None:
        est = _unit_estimator(served, prior + [u for p in periods_units for u in p])
    for s in steps:
        dates = scheduled.get(s) or []
        if served is None or s not in servable or not dates:
            beyond.append(s)
            continue
        # split-conformal: |standardised residual| of this step when it has enough, else pooled over
        # every selected step (and this one); symmetric around the unchanged point
        own = [e / math.sqrt(c) for e, c in errors[served][s]]
        if len(own) >= SCHEDULE_CONFORMAL_MIN_STEP:
            z, pool = own, "step"
        else:
            z, pool = [e / math.sqrt(c) for k in sorted(set(chosen) | {s}) for e, c in errors[served][k]], "pooled"
        radius, rank = conformal_radius(z)
        point = sum(est(d) for d in dates)
        root = math.sqrt(len(dates))
        p50 = max(point, 0.0)
        points[s] = {"p50": p50, "p10": min(max(point - root * radius, 0.0), p50),
                     "p90": max(point + root * radius, p50), "residuals": len(z),
                     "units": len(dates), "band": pool, "band_rank": f"{rank}/{len(z)}"}
    return {"served": served, "scores": scores, "points": points, "beyond": beyond,
            "residuals": sum(len(errors[served][s]) for s in chosen) if served else 0}

