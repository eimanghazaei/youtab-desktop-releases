"""R4 closed-form forecasts and review flags behind owned snapshot reads.

No model provider, artifact store or authority. Future outcomes and fraud intent
are never verified by reproducibility of these calculations.
"""
from collections import defaultdict, deque
from datetime import date
from decimal import Decimal, localcontext
from fractions import Fraction
from hashlib import sha256
import json
import math
import sqlite3
from statistics import median
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from app.files.reconciliation import FinancialMapping, records
from app.files.delimited_data import _table_rows


class PredictiveQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    operation: Literal["finance.forecast", "finance.risk-review"]
    mapping: FinancialMapping
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    period_start: str = Field(min_length=10, max_length=10)
    as_of: str = Field(min_length=10, max_length=10)
    minor_units: int = Field(default=2, ge=0, le=6, strict=True)
    horizon: int = Field(default=7, ge=1, le=7, strict=True)
    coverage_complete: bool = Field(default=False, strict=True)
    cadence: Literal["calendar_days", "weekdays_without_holiday_calendar"] = "calendar_days"
    party_column: str | None = Field(default=None, min_length=1, max_length=100)
    duplicate_window_days: int = Field(default=3, ge=0, le=7, strict=True)
    max_details: int = Field(default=25, ge=1, le=50, strict=True)

    @property
    def period_end(self):
        return self.as_of

    @property
    def window_days(self):
        return 0

    @model_validator(mode="after")
    def dates(self):
        lo, hi = date.fromisoformat(self.period_start), date.fromisoformat(self.as_of)
        if lo.isoformat() != self.period_start or hi.isoformat() != self.as_of or not 0 <= (hi-lo).days < 366:
            raise ValueError("explicit ISO period of at most366 days required")
        if self.operation == "finance.risk-review" and self.party_column is None:
            raise ValueError("explicit counterparty column required")
        return self


def _text(number):
    with localcontext() as ctx:
        ctx.prec = 80
        number = Fraction(number)
        value = (Decimal(number.numerator) / Decimal(number.denominator)).quantize(Decimal("0.000001"))
    return format(value, "f") if value else "0.000000"


def _point(name, values, step, readback=False, season=7):
    """R4 labour.series_candidate, daily cadence; independent trend formulas."""
    n = len(values)
    if name == "train_mean":
        return sum(values, Fraction()) / n
    if name == "recent_mean":
        return sum(values[-4*season:], Fraction()) / min(n, 4*season)
    if name == "seasonal_naive":
        return values[n + step - 1 - season * math.ceil(step/season)]
    if readback:
        sx, sy = sum(range(n)), sum(values, Fraction())
        slope = (n * sum((i*v for i,v in enumerate(values)), Fraction()) - sx*sy) / (n*sum(i*i for i in range(n))-sx*sx)
        return sy/n + slope*(Fraction(n-1+step)-Fraction(sx,n))
    centre, mean = Fraction(n-1,2), sum(values, Fraction())/n
    slope = sum(((i-centre)*(v-mean) for i,v in enumerate(values)), Fraction()) / sum((Fraction(i)-centre)**2 for i in range(n))
    return mean+slope*(n-1+step-centre)


def _quantile(values, p):
    values = sorted(values)
    position = Fraction(len(values)-1)*p
    low = position.numerator//position.denominator
    return values[low]+(values[min(low+1,len(values)-1)]-values[low])*(position-low)


def _forecast(rows, query, readback):
    if not query.coverage_complete:
        raise ValueError("explicit complete daily coverage declaration required")
    lo, hi = date.fromisoformat(query.period_start).toordinal(), date.fromisoformat(query.as_of).toordinal()
    if hi-lo+1 < 112:
        raise ValueError("insufficient history: minimum112 complete days")
    by_day = defaultdict(int)
    if readback:
        with sqlite3.connect(":memory:") as db:
            db.execute("CREATE TABLE observations(day INTEGER, amount TEXT)")
            db.executemany("INSERT INTO observations VALUES (?,?)", [(r["day"],r["amount"]) for r in rows])
            db.execute("PRAGMA query_only=ON")
            # Keep monetary summation exact even beyond SQLite integer limits.
            for day, amount in db.execute("SELECT day,amount FROM observations ORDER BY day,amount"):
                by_day[day] += int(Decimal(amount))
    else:
        for row in rows:
            by_day[row["day"]] += int(row["amount"])
    series_days = [d for d in range(lo,hi+1) if query.cadence=="calendar_days" or date.fromordinal(d).weekday()<5]
    if len(series_days)<112:
        raise ValueError("insufficient history: minimum112 declared-cadence observations")
    if any(day not in by_day for day in series_days):
        raise ValueError("missing calendar days; implicit zero fill forbidden")
    values = [Fraction(by_day[d]) for d in series_days]
    season = 7 if query.cadence=="calendar_days" else 5
    # Request-local sufficient statistics: reuse the same prefix fit across
    # horizons without sharing customer history between requests or tenants.
    fits = {}
    def point(name,history,step):
        key = (name,len(history))
        if name == "seasonal_naive":
            return _point(name,history,step,readback,season)
        if key not in fits:
            first = _point(name,history,1,readback,season)
            slope = _point(name,history,2,readback,season)-first if name=="linear_trend" else Fraction()
            fits[key] = (first,slope)
        first,slope = fits[key]
        return first+(step-1)*slope
    n = len(values)
    names = ("train_mean","recent_mean","linear_trend","seasonal_naive")
    # Disjoint chronological selection, calibration and holdout,28 days each.
    scores = {name:sum((abs(values[t]-point(name,values[:t],1)) for t in range(n-84,n-56)),Fraction())/28 for name in names}
    chosen = min(names,key=lambda name:(scores[name],names.index(name)))
    test_errors = [abs(values[t]-point(chosen,values[:t],1)) for t in range(n-28,n)]
    baseline = [abs(values[t]-values[t-season]) for t in range(n-28,n)]
    forecast = []
    future_days=[d for d in range(hi+1,hi+15) if query.cadence=="calendar_days" or date.fromordinal(d).weekday()<5]
    for step in range(1,query.horizon+1):
        residuals = [values[t+step-1]-point(chosen,values[:t],step) for t in range(n-56,n-28-step+1)]
        predicted = point(chosen,values,step)
        q10, q90 = _quantile(residuals,Fraction(1,10)), _quantile(residuals,Fraction(9,10))
        errors = [values[t+step-1]-point(chosen,values[:t],step) for t in range(n-28,n-step+1)]
        forecast.append({"kind":"forecast","date":date.fromordinal(future_days[step-1]).isoformat(),
            "point_minor":_text(predicted),"empirical_p10_minor":_text(predicted+q10),
            "empirical_p90_minor":_text(predicted+q90),"calibration_n":len(residuals),
            "holdout_n":len(errors),"holdout_mae_minor":_text(sum(map(abs,errors),Fraction())/len(errors)),
            "holdout_empirical_band_coverage":_text(Fraction(sum(q10<=e<=q90 for e in errors),len(errors)))})
    calibration_one = [values[t]-point(chosen,values[:t],1) for t in range(n-56,n-28)]
    lower, upper = _quantile(calibration_one,Fraction(1,10)), _quantile(calibration_one,Fraction(9,10))
    covered = sum(lower <= values[t]-point(chosen,values[:t],1) <= upper for t in range(n-28,n))
    artifact = {"recipe":"r4-series-daily-v1","candidate":chosen,"values":[str(v) for v in values],"as_of":query.as_of,
                "currency":query.currency,"minor_units":query.minor_units,"account":query.mapping.account_value,"cadence":query.cadence}
    summary = {"kind":"forecast_summary","currency":query.currency,"minor_units":query.minor_units,
        "period_start":query.period_start,"as_of":query.as_of,"horizon":query.horizon,
        "method":chosen,"history_days":n,"cadence":query.cadence,"selection_days":28,"calibration_days":28,"holdout_days":28,
        "excluded_observed_days":len(set(by_day)-set(series_days)),
        "excluded_net_amount_minor":str(sum(v for d,v in by_day.items() if d not in set(series_days))),
        "holdout_mae_minor":_text(sum(test_errors,Fraction())/28),"baseline_mae_minor":_text(sum(baseline,Fraction())/28),
        "beats_baseline":sum(test_errors)<sum(baseline),"future_outcome":"NOT_VERIFIABLE_NOW",
        "holdout_empirical_band_coverage":_text(Fraction(covered,28)),
        "interval_kind":"empirical_calibration_residuals_not_guaranteed_coverage",
        "model_version":sha256(json.dumps(artifact,sort_keys=True).encode()).hexdigest()}
    return {"rows":[summary,*forecast],"missing_fields":[]}


def _risk(raw, rows, query, readback):
    if len(rows)>20000:
        raise ValueError("risk review exceeds20000 scoped records")
    m=query.mapping
    iterator=_table_rows(raw,m.delimiter,m.data_format,m.sheet)
    names=next(iterator,[])
    if query.party_column not in names:
        raise ValueError("counterparty column missing")
    parties={}
    for cells in iterator:
        r=dict(zip(names,cells,strict=True))
        if r[m.currency]==query.currency and r[m.account]==m.account_value:
            party=r[query.party_column]
            if not party or len(party)>100:
                raise ValueError("invalid counterparty")
            parties[r[m.record_id]]=party
    ordered=sorted(rows,key=lambda r:(r["day"],r["id"]))
    duplicates={}
    if readback:
        with sqlite3.connect(":memory:") as db:
            ticks=[0]
            def budget():
                ticks[0]+=1
                return ticks[0]>20000
            db.set_progress_handler(budget,1000)
            db.execute("CREATE TABLE docs(i INTEGER, id TEXT, day INTEGER, amount TEXT, ref TEXT, party TEXT)")
            db.executemany("INSERT INTO docs VALUES(?,?,?,?,?,?)",[(i,r["id"],r["day"],r["amount"],r["ref"],parties[r["id"]]) for i,r in enumerate(ordered)])
            db.execute("CREATE INDEX docs_party ON docs(party,ref)")
            db.execute("CREATE INDEX docs_amount ON docs(party,amount,day)")
            db.execute("PRAGMA query_only=ON")
            for i,r in enumerate(ordered):
                earlier=db.execute("SELECT id FROM docs WHERE i<? AND party=? AND ref=? AND ref!='' ORDER BY i LIMIT 1",(i,parties[r["id"]],r["ref"])).fetchone()
                if earlier is None:
                    earlier=db.execute("SELECT id FROM docs WHERE i<? AND party=? AND amount=? AND day>=? ORDER BY i LIMIT 1",(i,parties[r["id"]],r["amount"],r["day"]-query.duplicate_window_days)).fetchone()
                    reason="same_party_amount_window"
                else:
                    reason="same_party_reference"
                if earlier:
                    duplicates[r["id"]]=(earlier[0],reason)
    else:
        refs={}; amounts=defaultdict(deque)
        for r in ordered:
            party=parties[r["id"]];key=(party,r["amount"])
            while amounts[key] and amounts[key][0]["day"]<r["day"]-query.duplicate_window_days:
                amounts[key].popleft()
            if r["ref"] and (party,r["ref"]) in refs:
                duplicates[r["id"]]=(refs[(party,r["ref"])],"same_party_reference")
            elif amounts[key]:
                duplicates[r["id"]]=(amounts[key][0]["id"],"same_party_amount_window")
            if r["ref"]:
                refs.setdefault((party,r["ref"]),r["id"])
            amounts[key].append(r)
    flags=[{"kind":"review_candidate","record_id":rid,"earlier_record_id":other,"reason":reason,
            "fraud_verdict":"NOT_ESTABLISHED"} for rid,(other,reason) in sorted(duplicates.items())]
    # R4 models.robust_z: log amounts against earlier-day history only.
    # A descriptive magnitude score is not a calibrated fraud probability.
    history=defaultdict(lambda:deque(maxlen=256))
    insufficient=no_spread=0
    def middle(items):
        if not readback:
            return median(items)
        ranked=sorted(items); n=len(ranked)
        return ranked[n//2] if n%2 else (ranked[n//2-1]+ranked[n//2])/2
    position=0
    while position<len(ordered):
        stop=position+1
        while stop<len(ordered) and ordered[stop]["day"]==ordered[position]["day"]:
            stop+=1
        batch=ordered[position:stop]
        for r in batch:
            value=int(r["amount"])
            if value<=0:
                continue
            previous=list(history[parties[r["id"]]])
            if len(previous)<30:
                insufficient+=1
                continue
            centre=middle(previous)
            spread=1.4826*middle([abs(v-centre) for v in previous])
            if spread==0:
                spread=1.2533*sum(abs(v-centre) for v in previous)/len(previous)
            if spread==0:
                no_spread+=1
                continue
            score=abs(math.log(value)-centre)/spread
            if score>=3.5:
                flags.append({"kind":"review_candidate","record_id":r["id"],"earlier_record_id":"",
                    "reason":"prior_history_log_amount_anomaly","robust_z":_text(Fraction(str(score))),
                    "history_n":len(previous),"fraud_verdict":"NOT_ESTABLISHED"})
        for r in batch:
            if int(r["amount"])>0:
                history[parties[r["id"]]].append(math.log(int(r["amount"])))
        position=stop
    flags.sort(key=lambda r:(r["record_id"],r["reason"]))
    summary={"kind":"risk_review_summary","records":len(rows),"flag_count":len(flags),
        "method":"r4-party-duplicates-and-prior-log-mad-v2","currency":query.currency,
        "amount_anomaly_threshold":"3.5","amount_history_cap":256,"amount_history_minimum":30,
        "insufficient_amount_history":insufficient,"no_amount_spread":no_spread,
        "fraud_probability":"NOT_AVAILABLE_WITHOUT_LABELLED_CALIBRATION","fraud_verdict":"NOT_ESTABLISHED",
        "details_truncated":len(flags)>query.max_details,"flags_sha256":sha256(json.dumps(flags,sort_keys=True).encode()).hexdigest()}
    return {"rows":[summary,*flags[:query.max_details]],"missing_fields":[]}


def analyze(raw,query,*,readback=False):
    rows=records(raw,query.mapping,query,readback=readback)
    if not rows:
        raise ValueError("no scoped observations")
    try:
        return _forecast(rows,query,readback) if query.operation=="finance.forecast" else _risk(raw,rows,query,readback)
    except sqlite3.OperationalError as exc:
        raise ValueError("predictive readback work budget exceeded") from exc


# Supervised source analysis reuses this canonical owning entry point.
from .predictive_suite import LearnedPredictiveQuery, analyze_learned
