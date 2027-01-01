"""Pure R4 fitted-model scoring; no donor execution/store/registry authority."""
from __future__ import annotations
import math
import time
from typing import Any as _Trace
from datetime import date, timedelta
from decimal import Decimal
from . import predictive_learning as learn, predictive_features as models, predictive_demand as demandfit
from .predictive_common import dec, prob, month_label, to_date

def _label_shift(artifact: dict, scoring: list[dict], predictions: list[dict], trace: _Trace) -> dict:
    """Collectability: move the calibrated probabilities to the scoring period's base rate,
    estimated by EM from ALL rows being scored (open invoices; no labels). A guard that fails
    keeps the probabilities as they were; either way the outcome is a trace step."""
    calibration = artifact["calibration"]
    began = time.perf_counter()
    if not artifact["beats_baseline"] or "shift_prior" not in calibration:
        info = {"status": "skipped", "reason_code": "SHIFT_NOT_CONFIGURED"}
    else:
        model = learn.fitted(artifact)
        scores = [learn._score(model, row) for row in scoring]
        probs = [learn.calibrate(calibration["blocks"], v) for v in scores if v is not None]
        _, info = learn.label_shift(probs, calibration["shift_prior"])
        if info["status"] == "applied":
            rate, base = float(info["estimated_rate"]), calibration["shift_prior"]
            r1, r0 = rate / base, (1.0 - rate) / (1.0 - base)
            for entry in predictions:
                p = learn._shift(float(entry["probability"]), r1, r0)
                entry.update(value=prob(p), probability=prob(p),
                             **{"class": "1" if p >= calibration["threshold"] else "0"})
    trace.steps.append({"step": f"label_shift:{info['status']}"
                        + (f":{info['reason_code']}" if info.get("reason_code") else ""),
                        "ms": dec((time.perf_counter() - began) * 1000, 3)})
    for entry in predictions:
        entry.setdefault("context", {})["label_shift"] = info["status"]
    return info

def _classify(name: str, artifact: dict, live: list[dict]) -> tuple[list[dict], list[dict]]:
    model = learn.fitted(artifact)
    calibration = artifact["calibration"]
    fallback = not artifact["beats_baseline"]
    predictions, skipped = [], []
    for row in live:
        if fallback:
            p = artifact["baseline"]["value"]
            explanation = [{"code": "BASELINE_SERVED", "params": {"baseline": "prior_rate"}}]
        else:
            scored = learn.score_row(model, row)
            if scored is None:
                skipped.append({"entity_id": row["_entity"], "reason_code": "UNSEEN_CATEGORY"})
                continue
            score, design = scored
            p = learn.calibrate(calibration["blocks"], score)
            explanation = learn.explain(model, design, artifact["design_means"], row, "log_odds")
        entry = {"entity_id": row["_entity"], "value": prob(p), "unit": "probability",
                 "probability": prob(p), "class": "1" if p >= calibration["threshold"] else "0",
                 "explanation": explanation}
        if name == "churn":
            entry["context"] = {"revenue_365": dec(Decimal(row["_revenue_365"])),
                                "currency": row["_currency"], "segment": row["segment"]}
        elif name == "lead_score":
            entry["context"] = {"open_opportunity": dec(Decimal(row["_open_opportunity"]))}
        elif name == "late_payment":
            entry["context"] = {"total": dec(Decimal(row["_total"])), "currency": row["_currency"],
                                "customer_id": row["_customer"]}
        elif name == "collectability":
            entry["context"] = {"customer_id": row["_customer"], "number": row["_number"],
                                "open_amount": dec(Decimal(row["_open"])), "currency": row["_currency"],
                                "due_at": row["_due"], "days_overdue": str(row["days_overdue"]),
                                "ageing_bucket": row["ageing_bucket"]}
        predictions.append(entry)
    return predictions, skipped

def _interval(point: float, cal: dict, scale: float = 1.0) -> dict:
    return {"p10": dec(max(point + cal["q10"] * scale, 0.0), 2),
            "p50": dec(max(point + cal["q50"] * scale, 0.0), 2),
            "p90": dec(max(point + cal["q90"] * scale, 0.0), 2)}

def _regress(name: str, artifact: dict, live: list[dict], horizon: int | None,
             frame: dict) -> tuple[list[dict], list[dict]]:
    model = learn.fitted(artifact)
    cal = artifact["calibration"]
    fallback = not artifact["beats_baseline"]
    predictions, skipped = [], []
    if name == "demand":
        stock = models.inventory(frame)
        for row in live:
            history = list(row["_history"])
            tail = list(row.get("_tail") or [0.0] * models.TAIL_DAYS)
            total = 0.0
            for step in range(1, (horizon or 1) + 1):
                index = row["_next_month"] + step - 1
                features = models.demand_features(history, tail, index)
                point, explanation = demandfit.point(artifact, model, features)
                total += point
                history.append(point)
                # later steps see the forecast month spread evenly over its days
                days = features["days"]
                tail = (tail + [point / days] * days)[-models.TAIL_DAYS:]
                entry = {"entity_id": row["_entity"], "period": month_label(row["_next_month"] + step - 1),
                         "value": dec(point, 2), "unit": "units", "explanation": explanation}
                if not fallback or artifact.get("served"):
                    # the band is calibrated for whichever candidate is served, baseline too.
                    # One-step residuals widened by sqrt(step): errors compound in a recursion.
                    width = max(features["mean6"], 1.0) if cal.get("scale") else 1.0
                    entry["interval"] = _interval(point, cal, width * step ** 0.5)
                predictions.append(entry)
            have = stock.get(row["_entity"])
            if have:
                available = have["on_hand"] - have["reserved"]
                monthly = total / (horizon or 1)
                predictions[-1]["inventory"] = {
                    "on_hand": str(have["on_hand"]), "reserved": str(have["reserved"]),
                    "available": str(available), "reorder_point": str(have["reorder_point"]),
                    "forecast_total": dec(total, 2), "unit": "units",
                    "cover_months": dec(available / monthly, 2) if monthly > 0 else None}
        return predictions, skipped
    if name == "days_to_pay":
        return _days_to_pay(artifact, model, live, fallback)
    for row in live:
        if fallback:
            point = artifact["baseline"]["train_mean"]
            explanation = [{"code": "BASELINE_SERVED", "params": {"baseline": "train_mean"}}]
            interval = None
        else:
            scored = learn.score_row(model, row)
            if scored is None:
                skipped.append({"entity_id": row["_entity"], "reason_code": "UNSEEN_CATEGORY"})
                continue
            point = max(scored[0], 0.0)
            explanation = learn.explain(model, scored[1], artifact["design_means"], row, "days")
            interval = _interval(point, cal)
        promised = row["promised_days"]
        entry = {"entity_id": row["_entity"], "value": dec(point, 2), "unit": "days",
                 "explanation": explanation,
                 "context": {"ordered_at": row["_ordered"], "promised_at": row["_promised"],
                             "ship_date_p50": (to_date(row["_ordered"])
                                               + timedelta(days=round(point))).isoformat(),
                             "expected_days_late": dec(max(point - promised, 0.0), 2)}}
        if interval is not None:
            entry["interval"] = interval
            residuals = cal["residuals"]
            late = sum(1 for r in residuals if point + r > promised) / len(residuals)
            entry["probability"] = prob(late)           # P(ship later than promised)
        predictions.append(entry)
    return predictions, skipped

def _days_to_pay(artifact: dict, model, live: list[dict], fallback: bool) -> tuple[list, list]:
    """C9 scoring. Fallback serves the per-row baseline (customer prior mean) with the band
    calibrated for it. An open invoice is already `age` days old, so the point and the band are
    raised to it and held at the cap: T is capped, a value at the cap means cap or more."""
    cal, cap = artifact["calibration"], float(models.PAY_CAP_DAYS)
    predictions, skipped = [], []
    for row in live:
        if fallback:
            point, bands = row["prior_mean_days"], cal["baseline"]
            explanation = [{"code": "BASELINE_SERVED", "params": {"baseline": "customer_prior_mean"}}]
        else:
            scored = learn.score_row(model, row)
            if scored is None:
                skipped.append({"entity_id": row["_entity"], "reason_code": "UNSEEN_CATEGORY"})
                continue
            point, bands = scored[0], cal
            explanation = learn.explain(model, scored[1], artifact["design_means"], row, "days")
        age = float(row["_age"])

        def held(value: float) -> float:
            return min(max(value, age, 0.0), cap)

        point = held(point)
        entry = {"entity_id": row["_entity"], "value": dec(point, 2), "unit": "days",
                 "interval": {"p10": dec(held(point + bands["q10"]), 2),
                              "p50": dec(held(point + bands["q50"]), 2),
                              "p90": dec(held(point + bands["q90"]), 2)},
                 "explanation": explanation,
                 "context": {"issued_at": row["_issued"], "due_at": row["_due"],
                             "age_days": str(row["_age"]), "remaining_days": dec(point - age, 2),
                             "capped_at_days": str(models.PAY_CAP_DAYS),
                             "at_cap": point >= cap,
                             "total": row["_total"], "currency": row["_currency"]}}
        predictions.append(entry)
    return predictions, skipped
