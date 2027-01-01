"""Bind the original request to local snapshot readers. No model or network access."""
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal
from fractions import Fraction
import hashlib
import json
import re

from .work_intent import PersonalIntent

# Require the person, never a document or a model, to attest coverage.
_SCOPE = re.compile(r"(?:[.;؛]\s*|\s+(?:using|with|from|با|met)\s+)(?:a |the |de )?(?:complete snapshot|complete export|volledige export|داده کامل|داده های کامل|اطلاعات کامل)\s+([a-z]{3}|dollar)\s+(?:as of |تا |per )?(\d{4}-\d\d-\d\d)(?:[;,، ]+(?:with )?((?:stable attributes|stabiele kenmerken|ویژگی ثابت)))?[.]?$")
_FAMILIES = {
    "churn": ("customer", r"churn|attrition|klantverloop|ریزش", r"90 days?|90 dagen|۹۰ روز|90 روز"),
    "purchase": ("customer", r"purchase|buy|conversion|aankoop|خرید", r"90 days?|90 dagen|۹۰ روز|90 روز"),
    "demand": ("amount", r"demand|vraag|تقاضا", r"next month|volgende maand|ماه آینده"),
    "delivery": ("days", r"delivery time|shipping time|levertijd|زمان ارسال", None),
    "decisions": ("profit", r"rank|prioritize|prioriteer|رتبه بندی", None),
    "shipment_gap": ("rows", r"without shipments?|not (?:yet )?shipped|(?:still )?waiting to be shipped|(?:nog )?niet verzonden|بدون ارسال", None),
    "duplicates": ("rows", r"duplicate invoices?|repeated invoices?|dubbele facturen|فاکتورهای تکراری|فاکتور های تکراری", None),
    "forecast": ("profit", r"profit and loss|profit|p&l|winst|سود و زیان|سود", r"next month|volgende maand|ماه آینده"),
}


# Month names must not depend on the Windows display locale.
_MONTHS = {name: index for names in (
    "january february march april may june july august september october november december",
    "januari februari maart april mei juni juli augustus september oktober november december",
) for index, name in enumerate(names.split(), 1)}
_COVERAGE = re.compile(
    r"[?.;!]\s*(?:(?:the |de )?(?:complete export|volledige export|complete snapshot) is in "
    r"(?P<currency>[a-z]{3}) (?:as of|tot en met)|(?:the )?books are complete through|"
    r"alle cijfers tot en met) (?P<end>\d{4}-\d\d-\d\d|(?:\d{1,2} )?[a-z]+ \d{4})"
    r"(?: staan in dit bestand)?\.?$"
)


def _coverage(text):
    """Bind an inclusive reporting date. Never assume a current period or FX rate."""
    from calendar import monthrange

    match = _COVERAGE.search(text)
    if not match:
        return text
    body = text[:match.start()].strip()
    currency = match["currency"]
    if not currency:
        unit = re.search(r" in (usd|gbp|eur|dollars?)$", body)
        if not unit:
            raise ValueError("work_clarify_currency")
        body = body[:unit.start()]
        # A dollar sign alone does not distinguish CAD, USD or other dollars.
        currency = "dollar" if unit[1].startswith("dollar") else unit[1]
    end = match["end"]
    try:
        if " " in end:
            *days, month, year = end.split()
            y, m = int(year), _MONTHS[month]
            end = date(y, m, int(days[0]) if days else monthrange(y, m)[1]).isoformat()
        else:
            date.fromisoformat(end)
    except (ValueError, KeyError):
        raise ValueError("work_clarify_history") from None
    return f"{body}; complete snapshot {currency} {end}"


def resolve_snapshot(text):
    """Match concepts in any order and reject unconsumed constraints or conflicting intents."""
    # Preserve dates, negation and unsupported filters. Normalize spelling only.
    text = text.translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩يك", "01234567890123456789یک"))
    text = " ".join(text.replace("‌", " ").replace("لطفاً", "لطفا").split())
    # A prohibition concerns the action. "Not shipped" is a record state.
    if re.search(r"\b(?:do not|don't|don’t|never) (?:forecast|predict|estimate|calculate|show|list|analyse|analyze)\b", text) or (
        re.search(r"\b(?:voorspel|voorspellen|bereken|berekenen|toon|schat|analyseer)\b", text)
        and re.search(r"\b(?:geen|nooit|niet)\b", text)
    ):
        raise ValueError("work_clarify_negated")
    if re.fullmatch(r"(?:can you|could you) (?:forecast|predict) (?:it|that)[?]?|kun je (?:dat|het) voorspellen[?]?", text):
        raise ValueError("work_clarify_forecast_subject")
    text = _coverage(text)
    match = _SCOPE.search(text)
    if not match:
        return None
    currency, cutoff, stable = match.groups()
    body = text[:match.start()].strip(" .?!؟")
    # Leave all unknown words for the refusal check below.
    body = re.sub(r"(?<!\w)(?:ماه بعدی?|ماه پیش رو|ماه آتی)(?!\w)", "ماه آینده", body)
    body = re.sub(r"(?<!\w)(?:پیشبینی|برآورد|تخمین)(?!\w)", "پیش بینی", body)
    # Interpret take-home earnings only in a complete monthly accounts context.
    body = re.sub(r"^(?:given|based on) the figures in (?:this|the) spreadsheet, ", "", body)
    body = re.sub(r"^how much (?:do you think we(?:'ll| will)|will we) make ", "forecast profit ", body)
    body = re.sub(r"^wat houden we (volgende maand)(?: naar verwachting)? over$", r"voorspel winst \1", body)
    candidates = []
    for op, (measure, concept, period) in _FAMILIES.items():
        tail, count = re.subn(r"(?<!\w)(?:"+concept+r")(?!\w)", " ", body)
        if count != 1:
            continue
        if period:
            tail, count = re.subn(r"(?<!\w)(?:"+period+r")(?!\w)", " ", tail)
            if count != 1:
                continue
        if op == "duplicates" and not re.search(r"suspicious payments|payment anomalies|verdachte betalingen|پرداخت مشکوک|پرداخت های مشکوک", tail):
            continue
        if op == "decisions" and not (("impact" in tail and "confidence" in tail) or ("اثر مالی" in tail and "اطمینان" in tail)):
            continue
        qualifiers = {
            "churn": "customers?|at risk|likely|client|klanten|مشتریان|مشتری|کدام|ریسک|آینده",
            "purchase": "leads?|probability|likelihood|chance|next|prospects?|kans|احتمال|سرنخ ها|سرنخ|آینده",
            "delivery": "orders?|orders|سفارش ها|سفارش",
            "demand": "products?|units|product|محصول|کالا|هر",
            "decisions": "actions?|expected|financial|impact|confidence|review|invoice|delivery|اقدام ها|اثر مالی|اطمینان|بر اساس|فاکتور|ارسال",
            "shipment_gap": "orders?|zijn|bestellingen|سفارش ها|سفارش",
            "duplicates": "suspicious payments|payment anomalies|verdachte betalingen|پرداخت مشکوک|پرداخت های مشکوک",
            "forecast": "monthly|net|ماهیانه|خالص|ما|چقدر خواهد بود|چقدر می شود|چقدر میشه|به من بگو|میشه|می توانی|رو|برام|بزن|می خوام بدونم",
        }[op]
        tail = re.sub(r"(?<!\w)(?:"+qualifiers+r")(?!\w)", " ", tail)
        tail = re.sub(r"(?<!\w)(?:please|can you|could you|i want to|show me|give me|tell me|which|what is|are|will|the|of|a|an|in|over|next|within|per|by|for|and|to|during|predict|estimate|forecast|identify|find|check|flag|list|our|my|expected|voorspel|toon|voor|en|de|per|van|welke|لطفا|پیش بینی|برای|به تفکیک|را|و|کن|بده|نشان|در|بگو|پیدا|بررسی)(?!\w)", " ", tail)
        if not tail.strip(" ,،"):
            candidates.append((PersonalIntent(operation=op, measure=measure),
                               dict(currency=currency.upper(), cutoff=cutoff, stable=bool(stable))))
    if currency == "dollar" and any(item.operation != "forecast" for item, _ in candidates):
        raise ValueError("work_clarify_currency")
    if len(candidates) != 1:
        raise ValueError("work_clarify_scope_or_filter")
    return candidates[0]


def _cash_review(frame, cutoff, currency, readback):
    # Compare allocations against actual receipts, without alleging fraud.
    invoices, payments = frame["invoice"], frame["payment"]
    invoices = {r["id"]:r for r in invoices if r["issued_at"] <= cutoff}
    payments = {r["id"]:r for r in payments if r["received_at"] <= cutoff}
    if not invoices or not payments or not frame["payment_allocation"]:
        raise ValueError("work_clarify_columns")
    nums = Counter(i["number"] for i in invoices.values() if i["number"])
    duplicates = sorted(k for k,n in nums.items() if n>1)
    amount = (lambda v: Fraction(Decimal(str(v)))) if readback else (lambda v: Decimal(str(v)))
    totals = defaultdict(int)
    anomalies = set()
    for item in frame["payment_allocation"]:
        pid = item["payment_id"]
        invoice = invoices[item["invoice_id"]]
        payment = payments[pid]
        totals[pid] += amount(item["amount"])
        if payment["customer_id"] != invoice["customer_id"] or payment["received_at"] < invoice["issued_at"]:
            anomalies.add(pid)
    for pid, row in payments.items():
        if totals[pid] > amount(row["amount"]):
            anomalies.add(pid)
    return [["Repeated invoice numbers",str(len(duplicates))],["Examples",", ".join(duplicates[:5]) or "—"],
            ["Review payments (overallocated, customer mismatch or early)",str(len(anomalies))],
            ["Payment IDs",", ".join(sorted(anomalies)[:5]) or "—"]]


def _monthly(raw, ext, params, readback):
    from .work_analytics import table
    from .prediction import _point
    sheet, rows = table(raw, ext, "period revenue cost currency")
    if params["currency"] == "DOLLAR":
        # Bind the colloquial unit to a single explicit file currency, never convert.
        units = {row["currency"] for row in rows}
        if len(units) != 1 or not units <= {"USD", "CAD", "AUD", "NZD", "SGD", "HKD"}:
            raise ValueError("work_clarify_currency")
        params = dict(params, currency=next(iter(units)))
    def _money(value):
        if not re.fullmatch(r"-?[0-9]{1,18}(?:\.[0-9]{1,8})?",value):
            raise ValueError("work_clarify_columns")
        return Decimal(value)
    months = {}
    cutoff = date.fromisoformat(params["cutoff"])
    end = cutoff.year*12+cutoff.month
    from calendar import monthrange
    if cutoff.day != monthrange(cutoff.year,cutoff.month)[1]:
        raise ValueError("work_clarify_history")
    for row in rows:
        day = date.fromisoformat(row["period"]+"-01")
        key = day.year*12+day.month
        if row["currency"] != params["currency"] or key in months:
            raise ValueError("work_clarify_history")
        months[key] = Fraction(_money(row["revenue"])) - Fraction(_money(row["cost"]))
    if not 24<=len(rows)<=600 or set(months)!=set(range(end-len(rows)+1,end+1)):
        raise ValueError("work_clarify_history")
    series = [months[k] for k in sorted(months)]
    # Select on pre-test data and reserve six untouched one-month origins.
    def mae(method, start, stop):
        return sum(abs(_point(method,series[:i],1,readback,12)-series[i]) for i in range(start,stop))/(stop-start)
    chosen=min(("seasonal_naive","recent_mean","linear"),key=lambda m:mae(m,len(series)-12,len(series)-6))
    error=mae(chosen,len(series)-6,len(series))
    return params["currency"],sheet,len(rows),str(_point(chosen,series,1,readback,12)),[["Method",chosen],["6-month holdout MAE",str(error)]]


def run_snapshot(raw, ext, plan, readback):
    from . import predictive_suite as suite
    intent, params = plan
    op = intent.operation
    cutoff, currency = params["cutoff"],params["currency"]
    date.fromisoformat(cutoff)
    header = dict(operation="dataset.analysis", column=op, sheet=None, **params)
    if op=="forecast":
        header["currency"],header["sheet"],count,value,metrics=_monthly(raw,ext,params,readback)
    else:
        if ext!="json":
            raise ValueError("work_clarify_columns")
        common=dict(as_of=cutoff, currency=currency, coverage_complete=True)
        family={"churn":"churn","purchase":"lead_score","delivery":"delivery_time","demand":"demand"}.get(op)
        if family:
            query=suite.LearnedPredictiveQuery(operation="finance.predictive-model",family=family,
                analysis_basis="request_local_fit_no_persistent_adoption",stable_entity_attributes_confirmed=params["stable"],
                horizon=90 if op=="purchase" else 1,max_predictions=3,**common)
        else:
            extra = (dict(process_mode="not_shipped_after_days",calendar_days_threshold=0)
                     if op=="shipment_gap" else dict(domains=("invoices","delivery") if op=="decisions" else ("credit",)))
            query=suite.EnterpriseAnalysisQuery(operation="organization.process-gaps" if op=="shipment_gap" else "organization.decisions",
                source_reference=hashlib.sha256(raw).hexdigest(),max_outputs=5,**common,**extra)
        frame,kind=suite.parse_snapshot(raw,query)
        count=sum(len(rows) for rows in frame.values())
        header["parameters"]=query.model_dump(mode="json")
        if op=="duplicates":
            metrics=_cash_review(frame,cutoff,currency,readback)
            value="Review flags only"
        else:
            reader=suite.analyze_learned if family else suite.analyze_enterprise
            result=reader(raw,query,readback=readback)
            if result["missing_fields"] or not result["rows"]:
                raise ValueError("work_clarify_columns")
            summary,*items=result["rows"]
            value=str(summary["matched_predictions" if family else "matched"])+" matches"
            metrics=[[str(i),r.get("prediction",r.get("item"))] for i,r in enumerate(items,1)]
            metrics.append(["Evidence",suite.canonical(summary)])
        if op == "delivery":
            metrics.append(["Time basis", "Days from order to shipment, excluding transit."])
        metrics.append(["Source",kind])
    metrics.append(["As of",cutoff])
    if op not in ("shipment_gap","duplicates"):
        metrics.append(["Scope","Estimate or review only. Future outcomes are not verified."])
    if sum(len(v) for _,v in metrics)>32000:
        raise ValueError("work_clarify_scope_or_filter")
    return header,dict(rows=[dict(rows_scanned=count,value=value,metrics=metrics)],missing_fields=[])
