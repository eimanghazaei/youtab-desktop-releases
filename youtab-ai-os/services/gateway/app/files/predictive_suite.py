"""Request-local supervised model analysis on one already-authorized snapshot.

No network, executable artifact loading, persistent model registry or adoption.
The canonical file route owns source authority; the original Brain owns proof.
"""
from __future__ import annotations

import hashlib
import json
import math
from bisect import bisect_left
from datetime import date, timedelta
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from pydantic import BaseModel, ConfigDict, Field, model_validator, field_validator
from typing import Literal
from . import predictive_features as features, predictive_learning as learn, predictive_demand as demandfit
from . import predictive_scoring as scoring
from .predictive_common import PredictiveRefusal, Refusal, dec

FRAME_COLUMNS = {'customer': ('id', 'segment', 'status', 'credit_limit', 'created_at'), 'invoice': ('id', 'customer_id', 'number', 'issued_at', 'due_at', 'currency', 'subtotal', 'tax', 'total', 'status', 'paid_at'), 'invoice_line': ('id', 'invoice_id', 'product_id', 'qty', 'unit_price', 'line_total'), 'payment': ('id', 'customer_id', 'received_at', 'amount', 'currency'), 'payment_allocation': ('id', 'payment_id', 'invoice_id', 'amount'), 'lead': ('id', 'source', 'customer_id', 'last_contacted_at', 'qualified'), 'opportunity': ('id', 'customer_id', 'stage', 'amount', 'expected_close_at'), 'activity': ('id', 'customer_id', 'kind', 'due_at', 'done'), 'ticket': ('id', 'customer_id', 'priority', 'status', 'opened_at', 'resolved_at'), 'sales_order': ('id', 'customer_id', 'status', 'ordered_at', 'promised_at', 'currency', 'total'), 'order_line': ('id', 'order_id', 'product_id', 'qty', 'line_total'), 'shipment': ('id', 'order_id', 'shipped_at', 'status'), 'product': ('id', 'category', 'list_price', 'cost', 'active'), 'stock': ('id', 'product_id', 'warehouse', 'qty_on_hand', 'qty_reserved', 'reorder_point'), 'purchase_order': ('id', 'status', 'ordered_at', 'promised_at'), 'journal_entry': ('id', 'posted_at', 'account_id', 'debit', 'credit'), 'account': ('id', 'code', 'category'), 'employee': ('id', 'department'), 'bill': ('id', 'supplier_id', 'number', 'issued_at', 'due_at', 'total', 'status', 'paid_at')}
FAMILIES=("churn","lead_score","demand","late_payment","collectability","days_to_pay","delivery_time","sales_trend")
FRAME_COLUMNS["monthly_sales"]=("id","period","amount","currency")
FRAME_COLUMNS.update({
    "units":("id","unit_id","time"),
    "specifications":("id","unit_id","feature_code","feature_value","feature_value_alt"),
    "hours":("id","unit_id","department","hours","employee"),
    "monthly":("id","time","recession","real_output"),
    "annual":("id","country","indicator","year","value"),
    "order_invoice_link":("id","order_id","invoice_id"),
    "delivery_line":("id","order_id","product_id","qty","delivered_at"),
})
MAX_SOURCE_BYTES=20*1024*1024
MAX_TOTAL_ROWS=50000


class FinancialObservationPin(BaseModel):
    model_config=ConfigDict(extra="forbid",frozen=True)
    file_id: str=Field(min_length=1,max_length=64)
    sha256: str=Field(pattern=r"^[a-f0-9]{64}$")
    version: str=Field(pattern=r"^[a-f0-9]{64}$")


class CustomerProfitScope(BaseModel):
    """Confirmed source semantics for the bounded A3 customer analysis."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    period_start: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    cost_basis: Literal["same_snapshot_product_unit_cost_confirmed"]
    profit_filter: Literal["all", "profit", "loss"] = "all"
    revenue_below: Decimal | None = Field(default=None, gt=0, le=Decimal("1e18"), max_digits=36, decimal_places=18)
    bottom_n: int | None = Field(default=None, ge=1, le=100, strict=True)
    upsell_basis: Literal["period_buyers_current_opportunity_snapshot"] | None = None
    open_stages: tuple[str, ...] = Field(default=(), max_length=16)
    closed_stages: tuple[str, ...] = Field(default=(), max_length=16)

    @model_validator(mode="after")
    def valid_filters(self):
        if date.fromisoformat(self.period_start).isoformat() != self.period_start:
            raise ValueError("customer profit needs a canonical period start")
        if self.revenue_below is not None and self.bottom_n is not None:
            raise ValueError("choose a revenue threshold or bottom count")
        stages = (*self.open_stages, *self.closed_stages)
        if self.upsell_basis:
            if (not self.open_stages or not self.closed_stages
                    or any(not stage or stage != stage.strip() or len(stage) > 80 for stage in stages)
                    or len(set(stages)) != len(stages)):
                raise ValueError("upsell needs disjoint confirmed current stages")
        elif stages:
            raise ValueError("stage mappings apply only to current upsell")
        return self


class EnterpriseAnalysisQuery(BaseModel):
    """Read-only views over the same pinned organization snapshot, not an executor."""
    model_config=ConfigDict(extra="forbid",frozen=True)
    operation: Literal["organization.decisions","organization.process-gaps","organization.efficiency","organization.macro-scenario","organization.risk-review","organization.three-way-match","organization.customer-profit"]
    as_of: str=Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    currency: str=Field(pattern=r"^[A-Z]{3}$")
    coverage_complete: bool=Field(strict=True)
    source_reference: str=Field(min_length=1,max_length=128)
    max_outputs: int=Field(default=25,ge=1,le=100,strict=True)
    data_format: Literal["json"]="json"
    domains: tuple[Literal["invoices","credit","customers","leads","inventory","delivery","collections"],...]=()
    model_queries: tuple[dict,...]=Field(default=(),max_length=3)
    source_mode: Literal["canonical_snapshot","mapped_sources_manifest"]="canonical_snapshot"
    review_mode: Literal["recommendations","financial_oversight"]="recommendations"
    financial_sources: dict[Literal["reconciliation","ledger","receivables","payables","settlement","payroll","forecast"],FinancialObservationPin]=Field(default_factory=dict,max_length=7)
    financial_period_start: str | None=Field(default=None,pattern=r"^\d{4}-\d{2}-\d{2}$")
    process_mode: Literal["source_links","not_shipped_after_days","shipped_late","shipment_status_no_date","status_mismatch"]="source_links"
    calendar_days_threshold: int | None=Field(default=None,ge=0,le=3652058,strict=True)
    confirmed_only: bool=Field(default=False,strict=True)
    country: str | None=Field(default=None,pattern=r"^[A-Z]{2,3}$")
    inflation_pct: Decimal | None=Field(default=None,ge=-20,le=300)
    baseline_inflation_pct: Decimal | None=Field(default=None,ge=-20,le=300)
    price_passthrough: Decimal | None=Field(default=None,ge=0,le=Decimal("1.5"))
    recession: Literal["none","mild","moderate","severe"] | None=None
    horizon_months: int | None=Field(default=None,ge=1,le=12,strict=True)
    risk_mode: Literal["purchase_spikes","duplicate_supplier_bills","amount_patterns","invoice_anomalies"] | None=None
    approval_limit: Decimal | None=Field(default=None,gt=0,le=Decimal("1e18"))
    duplicate_window_days: int | None=Field(default=None,ge=0,le=31,strict=True)
    quantity_basis: Literal["same_product_unit_confirmed"] | None=None
    anomaly_threshold: Decimal | None=Field(default=None,ge=1,le=20)
    customer_profit: CustomerProfitScope | None = None

    @field_validator("inflation_pct","baseline_inflation_pct","price_passthrough","approval_limit","anomaly_threshold",mode="before")
    @classmethod
    def explicit_numbers(cls,value):
        if isinstance(value,bool):raise ValueError("scenario numeric constraints cannot be boolean")
        return value

    @model_validator(mode="after")
    def explicit_scope(self):
        if date.fromisoformat(self.as_of).isoformat()!=self.as_of or not self.coverage_complete:
            raise ValueError("canonical cutoff and explicitly complete snapshot required")
        if (self.operation == "organization.customer-profit") != (self.customer_profit is not None):
            raise ValueError("customer profit requires its explicit source contract")
        if self.customer_profit is not None:
            days = (date.fromisoformat(self.as_of) - date.fromisoformat(self.customer_profit.period_start)).days
            if not 0 <= days <= 365:
                raise ValueError("customer profit requires an ordered period of at most 366 days")
            if self.customer_profit.bottom_n is not None and self.customer_profit.bottom_n > self.max_outputs:
                raise ValueError("bottom count exceeds max_outputs")
        macro=(self.country,self.inflation_pct,self.baseline_inflation_pct,self.price_passthrough,self.recession,self.horizon_months)
        if self.operation=="organization.macro-scenario":
            if any(value is None for value in macro):raise ValueError("explicit scenario assumptions required;no defaults")
        elif any(value is not None for value in macro):raise ValueError("scenario constraints cannot be ignored by another operation")
        if self.operation=="organization.decisions":
            if ((not self.domains and self.review_mode!="financial_oversight") or len(set(self.domains))!=len(self.domains)):
                raise ValueError("explicit distinct review domains required")
        elif self.domains:raise ValueError("decision domains cannot constrain another operation")
        if self.model_queries:
            if self.operation!="organization.decisions":raise ValueError("model inputs apply only to decision review")
            validated_decision_queries(self)
        if self.operation=="organization.risk-review":
            if self.risk_mode is None:raise ValueError("explicit risk analysis required")
            if (self.risk_mode=="amount_patterns")!=(self.approval_limit is not None):raise ValueError("approval limit required only for amount patterns")
            if (self.risk_mode=="duplicate_supplier_bills")!=(self.duplicate_window_days is not None):raise ValueError("duplicate window required only for supplier bill review")
            if (self.risk_mode=="invoice_anomalies")!=(self.anomaly_threshold is not None):raise ValueError("explicit anomaly threshold required only for invoice anomaly review")
        elif any(value is not None for value in (self.risk_mode,self.approval_limit,self.duplicate_window_days,self.anomaly_threshold)):
            raise ValueError("risk constraints cannot be ignored by another operation")
        if (self.operation=="organization.three-way-match")!=(self.quantity_basis is not None):
            raise ValueError("three-way matching requires confirmed compatible product units")
        if self.review_mode=="financial_oversight":
            if self.operation!="organization.decisions" or not self.financial_sources or self.financial_period_start is None:
                raise ValueError("financial oversight requires explicit pinned components and period")
            if (date.fromisoformat(self.financial_period_start).isoformat()!=self.financial_period_start or self.financial_period_start>self.as_of
                    or len({pin.file_id for pin in self.financial_sources.values()})!=len(self.financial_sources)):
                raise ValueError("financial oversight needs an ordered period and distinct component source files")
        elif self.financial_sources or self.financial_period_start is not None:raise ValueError("financial component constraints require financial oversight mode")
        if self.operation=="organization.process-gaps":
            if self.process_mode in {"source_links","shipment_status_no_date","status_mismatch"} and (self.calendar_days_threshold is not None or self.confirmed_only):raise ValueError("unused source-snapshot process constraints")
            if self.process_mode=="not_shipped_after_days" and self.calendar_days_threshold is None:raise ValueError("explicit calendar day threshold required")
            if self.process_mode=="shipped_late" and self.confirmed_only:raise ValueError("confirmed filter applies only to unshipped age")
        elif self.process_mode!="source_links" or self.calendar_days_threshold is not None or self.confirmed_only:raise ValueError("process date constraints cannot be ignored")
        return self

    @property
    def family(self):return self.operation

    @property
    def settlement_basis(self):return "dated_payment_allocations"

    @property
    def sales_value_basis(self):return None


def enterprise_required(query):
    if query.operation == "organization.customer-profit":
        required = ("customer", "invoice", "invoice_line", "product")
        return (*required, "opportunity") if query.customer_profit.upsell_basis else required
    if query.operation=="organization.three-way-match":return ("sales_order","order_line","invoice","invoice_line","order_invoice_link","delivery_line")
    if query.operation=="organization.risk-review":return ("bill",) if query.risk_mode=="duplicate_supplier_bills" else ("invoice",)
    if query.operation=="organization.process-gaps":return ("sales_order","shipment","invoice","order_invoice_link") if query.process_mode=="source_links" else ("sales_order","shipment")
    if query.operation=="organization.efficiency":return ("units","specifications","hours")
    if query.operation=="organization.macro-scenario":return ("journal_entry","account","monthly","annual")
    by_domain={"invoices":("invoice","invoice_line"),"credit":("invoice","customer","sales_order","payment","payment_allocation"),
               "customers":("customer","invoice","ticket"),"leads":("lead","customer","invoice","sales_order","opportunity","activity"),
               "inventory":("stock","product"),"delivery":("sales_order","shipment"),
               "collections":("invoice","payment","payment_allocation")}
    required={name for domain in query.domains for name in by_domain[domain]}
    for model in validated_decision_queries(query):required.update(features.SPECS[model.family]["views"])
    return tuple(sorted(required))


class LabelledClassificationQuery(BaseModel):
    """Explicit organization labels/columns; the model cannot invent their roles."""
    model_config=ConfigDict(extra="forbid",frozen=True)
    operation: Literal["finance.labelled-classification"]
    purpose: Literal["fraud","churn","purchase","credit"]
    as_of: str=Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    label_reference: str=Field(min_length=1,max_length=128)
    entity_column: str=Field(min_length=1,max_length=100)
    observed_column: str=Field(min_length=1,max_length=100)
    outcome_available_column: str=Field(min_length=1,max_length=100)
    label_column: str=Field(min_length=1,max_length=100)
    positive_label: str=Field(min_length=1,max_length=64)
    negative_label: str=Field(min_length=1,max_length=64)
    feature_columns: tuple[str,...]=Field(min_length=1,max_length=12)
    point_in_time_features_confirmed: bool=Field(strict=True)
    coverage_complete: bool=Field(strict=True)
    max_predictions: int=Field(default=10,ge=1,le=25,strict=True)
    data_format: Literal["delimited","json","xls","xlsx","sqlite","sql"]="delimited"
    delimiter: str=Field(default=",",pattern=r"^[,;\t|]$")
    sheet: str | None=Field(default=None,max_length=100)

    @model_validator(mode="after")
    def confirmed_scope(self):
        if date.fromisoformat(self.as_of).isoformat()!=self.as_of or not self.point_in_time_features_confirmed or not self.coverage_complete:
            raise ValueError("explicit complete point-in-time organization label evidence required")
        roles=(self.entity_column,self.observed_column,self.outcome_available_column,self.label_column)
        if len(set(roles))!=4 or self.positive_label==self.negative_label:raise ValueError("distinct source roles and positive/negative labels required")
        if len(set(self.feature_columns))!=len(self.feature_columns) or set(roles)&set(self.feature_columns) or any(not name.strip() or len(name)>100 for name in self.feature_columns):
            raise ValueError("bounded distinct non-outcome feature columns required")
        return self


class CreditLimitPolicy(BaseModel):
    """Owner-confirmed policy input, bound by the existing assigned-query version."""
    model_config=ConfigDict(extra="forbid",frozen=True)
    reference: str=Field(min_length=1,max_length=128)
    effective_from: str=Field(min_length=10,max_length=10)
    months_of_sales_cover: Decimal=Field(gt=0,le=24,max_digits=18,decimal_places=6)
    max_late_risk: Decimal=Field(gt=0,le=1,max_digits=18,decimal_places=6)
    min_limit: Decimal=Field(ge=0,le=Decimal("1e12"),max_digits=18,decimal_places=6)
    max_limit: Decimal=Field(gt=0,le=Decimal("1e12"),max_digits=18,decimal_places=6)
    rounding: Decimal=Field(gt=0,le=Decimal("1e12"),max_digits=18,decimal_places=6)
    sales_window_months: int=Field(ge=1,le=60,strict=True)
    min_history_invoices: int=Field(ge=1,le=5000,strict=True)

    @field_validator("months_of_sales_cover","max_late_risk","min_limit","max_limit","rounding",mode="before")
    @classmethod
    def numeric_policy_not_boolean(cls,value):
        if isinstance(value,bool):raise ValueError("explicit numerical policy required")
        return value

    @model_validator(mode="after")
    def valid_policy(self):
        if date.fromisoformat(self.effective_from).isoformat()!=self.effective_from or self.min_limit>self.max_limit:
            raise ValueError("canonical policy date and ordered credit bounds required")
        return self


class LearnedPredictiveQuery(BaseModel):
    model_config=ConfigDict(extra="forbid",frozen=True)
    operation: Literal["finance.predictive-model"]
    source_mode: Literal["canonical_snapshot","mapped_sources_manifest"]="canonical_snapshot"
    family: Literal["churn","lead_score","demand","late_payment","collectability","days_to_pay","delivery_time","sales_trend"]
    as_of: str = Field(min_length=10,max_length=10)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    horizon: int = Field(default=1,ge=1,le=90,strict=True)
    max_predictions: int = Field(default=10,ge=1,le=25,strict=True)
    coverage_complete: bool = Field(strict=True)
    analysis_basis: Literal["request_local_fit_no_persistent_adoption"]
    stable_entity_attributes_confirmed: bool = Field(strict=True)
    data_format: Literal["json"]="json"
    credit_policy: CreditLimitPolicy | None=None
    settlement_basis: Literal["dated_payment_allocations","dated_invoice_full_clearing"]="dated_payment_allocations"
    result_mode: Literal["predictions_and_evaluation","evaluation_only"]="predictions_and_evaluation"
    sales_history_start: str | None=Field(default=None,pattern=r"^\d{4}-\d{2}$")
    sales_value_basis: Literal["net_invoice_subtotal_signed_credit_notes","confirmed_monthly_sales_aggregate"] | None=None

    @model_validator(mode="after")
    def explicit_model_scope(self):
        if date.fromisoformat(self.as_of).isoformat()!=self.as_of or not self.coverage_complete or not self.stable_entity_attributes_confirmed:
            raise ValueError("canonical cutoff,complete snapshot and stable entity attribute provenance required")
        allowed=(features.PURCHASE_WINDOWS if self.family=="lead_score" else (30,60,90) if self.family=="collectability" else range(1,13) if self.family=="demand" else range(1,7) if self.family=="sales_trend" else (1,))
        if self.horizon not in allowed:raise ValueError("unsupported explicit predictive horizon")
        if self.credit_policy is not None and (self.family!="late_payment" or self.credit_policy.effective_from>self.as_of):
            raise ValueError("credit policy requires late-payment family and effective source date")
        if self.family=="sales_trend":
            if self.sales_history_start is None or self.sales_value_basis is None:raise ValueError("explicit sales history and signed net-invoice basis required")
            date.fromisoformat(self.sales_history_start+"-01")
        elif self.sales_history_start is not None or self.sales_value_basis is not None:raise ValueError("sales-specific constraint cannot change another family")
        if self.settlement_basis=="dated_invoice_full_clearing" and self.family!="collectability":raise ValueError("full-clearing evidence mode is specific to collectability")
        if self.result_mode=="evaluation_only" and (self.family=="sales_trend" or self.credit_policy is not None):raise ValueError("evaluation-only mode cannot request forecasts or credit actions")
        return self


def validated_decision_queries(query):
    relevant={"churn":"customers","lead_score":"leads","demand":"inventory","late_payment":"credit", "delivery_time":"delivery","collectability":"collections"}
    result=[];seen=set()
    for raw in query.model_queries:
        model=LearnedPredictiveQuery.model_validate(raw)
        if (model.family not in relevant or relevant[model.family] not in query.domains or model.family in seen
                or model.as_of!=query.as_of or model.currency!=query.currency
                or model.credit_policy is not None or model.result_mode!="predictions_and_evaluation"
                or model.source_mode!="canonical_snapshot"
                or model.family=="demand" and model.horizon!=1):
            raise ValueError("decision models require distinct relevant families,same cutoff/currency and supported evaluated horizon")
        seen.add(model.family);result.append(model)
    return result


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False,default=str)


def recipe_digest():
    parent=Path(__file__).parent
    names=sorted(p.name for p in parent.glob("predictive_*.py"))
    # Hash the canonical LF checkout on both Windows and Linux.
    return hashlib.sha256(b"".join(name.encode()+b"\0"+(parent/name).read_bytes().replace(b"\r\n", b"\n")
                                   for name in names)).hexdigest()


def parse_snapshot(raw,query):
    if not 0<len(raw)<=MAX_SOURCE_BYTES:raise ValueError("predictive snapshot byte bound")
    def invalid(value):raise ValueError("nonfinite predictive JSON")
    def unique_keys(pairs):
        result={}
        for key,value in pairs:
            if key in result:raise ValueError("ambiguous duplicate predictive JSON key")
            result[key]=value
        return result
    payload=json.loads(raw,parse_float=Decimal,parse_constant=invalid,object_pairs_hook=unique_keys)
    if not isinstance(payload,dict) or set(payload)!={"as_of","source_kind","tables"} or payload["as_of"]!=query.as_of:
        raise ValueError("exact cutoff and typed predictive snapshot envelope required")
    if payload["source_kind"] not in {"synthetic_benchmark","organization_export","public_benchmark"}:raise ValueError("explicit source provenance required")
    frame=payload["tables"]
    if not isinstance(frame,dict) or set(frame)-set(FRAME_COLUMNS):raise ValueError("unknown predictive table roles")
    required=enterprise_required(query) if isinstance(query,EnterpriseAnalysisQuery) else ((("monthly_sales",) if query.sales_value_basis=="confirmed_monthly_sales_aggregate" else ("invoice",)) if query.family=="sales_trend" else features.SPECS[query.family]["views"])
    if query.settlement_basis=="dated_invoice_full_clearing":
        required=("invoice","customer")
        if "payment" in frame or "payment_allocation" in frame:raise ValueError("full-clearing event cohort cannot silently mix allocation evidence")
    if any(name not in frame for name in required):raise ValueError("required model source tables missing")
    total=0
    numeric={"credit_limit","subtotal","tax","total","qty","unit_price","line_total","amount","list_price","cost","qty_on_hand","qty_reserved","reorder_point","debit","credit","hours","recession","real_output","year","value"}
    for name,rows in frame.items():
        if not isinstance(rows,list):raise ValueError("table rows must be explicit lists")
        total+=len(rows)
        if total>MAX_TOTAL_ROWS:raise ValueError("predictive snapshot exceeds row budget")
        seen=set();allowed=set(FRAME_COLUMNS[name])|{"observed_at","completed_at","started_at","converted_at"}
        if name=="bill" or name=="opportunity" and getattr(query,"operation",None)=="organization.customer-profit":allowed.add("currency")
        if name=="order_line":allowed.add("unit_price")
        for row in rows:
            if not isinstance(row,dict) or set(row)-allowed or not isinstance(row.get("id"),str) or not 1<=len(row["id"])<=128 or row["id"] in seen:
                raise ValueError("unique bounded source IDs and known role columns required")
            seen.add(row["id"])
            if set(FRAME_COLUMNS[name])-set(row):raise ValueError("complete explicit source role columns required")
            if row.get("currency",query.currency)!=query.currency:raise ValueError("single confirmed model currency required;no implicit FX")
            for field,value in row.items():
                if value is None:
                    if name=="monthly_sales" and field=="period":raise ValueError("monthly sales period cannot be null")
                    unused=query.family in {"collectability","days_to_pay","late_payment"} and (name=="invoice" and field in {"subtotal","tax"} or name=="customer" and field=="credit_limit")
                    if not unused and (field in numeric or field in {"qualified","done","active"}):raise ValueError("numeric/boolean source cells cannot silently default")
                    continue
                if not isinstance(value,(str,int,bool,Decimal)) or isinstance(value,str) and len(value)>256:raise ValueError("bounded scalar source cells required")
                if field.endswith("_at") or field=="time":
                    if not isinstance(value,str) or date.fromisoformat(value).isoformat()!=value:raise ValueError("predictive dates require ISO calendar values")
                if field in numeric:
                    if isinstance(value,bool):raise ValueError("numeric source cannot be boolean")
                    try:number=Decimal(str(value))
                    except Exception as error:raise ValueError("invalid predictive numeric source") from error
                    if not number.is_finite() or abs(number)>Decimal("1e18"):raise ValueError("finite bounded predictive amounts required")
                    if isinstance(query,EnterpriseAnalysisQuery) and (len(number.as_tuple().digits)>40 or not -18<=number.as_tuple().exponent<=18):
                        raise ValueError("enterprise numeric precision exceeds exact calculation budget")
                    if name=="stock" and field in {"qty_on_hand","qty_reserved","reorder_point"} and number!=number.to_integral_value():
                        raise ValueError("inventory units must be explicit integers;no truncation")
                if field in {"qualified","done","active"} and not isinstance(value,bool):raise ValueError("strict boolean source cells required")
                if name=="monthly_sales" and field=="period" and (not isinstance(value,str) or len(value)!=7 or date.fromisoformat(value+"-01").isoformat()[:7]!=value):raise ValueError("canonical monthly sales period required")
            required_date={"invoice":"issued_at","sales_order":"ordered_at","payment":"received_at","ticket":"opened_at","journal_entry":"posted_at"}.get(name)
            if required_date is not None and row[required_date] is None:raise ValueError("source observation date cannot silently disappear")
            if name=="invoice" and (query.family in {"late_payment","days_to_pay"} or isinstance(query,EnterpriseAnalysisQuery) and query.operation != "organization.customer-profit") and row["status"]=="paid" and row["paid_at"] is None:
                raise ValueError("dated payment outcome required;paid status alone cannot label payment timeliness")
            if name=="invoice" and query.settlement_basis=="dated_invoice_full_clearing" and (row["status"]!="paid" or row["paid_at"] is None or row["paid_at"]<row["issued_at"]):
                raise ValueError("full-clearing cohort requires actual dated closed documents;no unpaid/censored labels invented")
    if not total and not (isinstance(query,EnterpriseAnalysisQuery) and query.review_mode=="financial_oversight" and query.financial_sources and not required):
        raise ValueError("empty predictive snapshot")
    return frame,payload["source_kind"]


def build_examples(frame,query):
    cutoff=date.fromisoformat(query.as_of)
    built=(features.BUILDERS[query.family](frame,cutoff,query.horizon) if query.family in features.HORIZON_BUILDERS else features.BUILDERS[query.family](frame,cutoff))
    if query.family=="lead_score" and query.horizon in features.TTC_WINDOWS and not built.get("time_to_conversion"):
        raise ValueError("short purchase horizon requires actual conversion timestamps")
    for row in built["labelled"]:
        stamp=row["_t"]
        if query.family=="demand":mature=stamp+1
        elif query.family in {"churn","lead_score","collectability"}:
            days=features.CHURN_WINDOW_DAYS if query.family=="churn" else query.horizon
            mature=stamp+timedelta(days=days)
        elif query.family=="late_payment":mature=stamp+timedelta(days=int(row["terms_days"])+1)
        else:mature=stamp+timedelta(days=math.ceil(row["y"])+1)
        row["_label_t"]=mature
    return built


def held_out_split(rows):
    ordered=sorted(rows,key=lambda r:(r["_t"],str(r["_id"])))
    stamps=sorted({r["_t"] for r in ordered})
    if len(stamps)<10:raise ValueError("independent temporal holdout requires ten distinct source times")
    boundary=stamps[max(1,int(len(stamps)*0.8))]
    fit=[r for r in ordered if r["_t"]<boundary and r["_label_t"]<boundary]
    held=[r for r in ordered if r["_t"]>=boundary]
    if not fit or len(held)<10:raise ValueError("independent holdout missing")
    return fit,held,boundary


def fit_model(built,query):
    rows,held,boundary=held_out_split(built["labelled"])
    spec=features.SPECS[query.family];counts=dict(built["counts"],labelled=len(rows))
    if spec["task"]=="classification":
        artifact=learn.train_classifier(rows,built["features"],spec["minimums"],counts,time_local=query.family=="collectability")
    elif query.family=="demand":
        artifact=demandfit.train(rows,built["features"],features.DEMAND_GBM_FEATURES,spec["minimums"],counts)
    elif query.family=="days_to_pay":
        artifact=learn.train_regressor(rows,built["features"],spec["minimums"],counts,lambda row,_:row["prior_mean_days"],"customer_prior_mean",floor=0.0,ceiling=float(features.PAY_CAP_DAYS),baseline_band=True,delay=lambda row:row["y"])
    else:
        artifact=learn.train_regressor(rows,built["features"],spec["minimums"],counts,lambda _,train:sum(r["y"] for r in train)/len(train),"train_mean",floor=0.0,delay=lambda row:row["y"])
    recipe=recipe_digest();digest=learn.data_hash(query.family,built["features"],rows,{"recipe":recipe,"as_of":query.as_of,"horizon":query.horizon})
    artifact.update(model=query.family,model_version=query.family+"-"+digest[:24],data_hash=digest,recipe_digest=recipe)
    return artifact,held,boundary,rows


def numeric_prediction(artifact,model,row,family):
    if artifact["task"]=="classification":
        if not artifact["beats_baseline"]:return float(artifact["baseline"]["value"])
        scored=learn.score_row(model,row)
        return None if scored is None else float(learn.calibrate(artifact["calibration"]["blocks"],scored[0]))
    if family=="demand":return demandfit.point(artifact,model,row)[0]
    if not artifact["beats_baseline"]:
        return float(row["prior_mean_days"]) if family=="days_to_pay" else float(artifact["baseline"]["train_mean"])
    scored=learn.score_row(model,row)
    if scored is None:return None
    value=max(scored[0],0.0)
    return min(value,float(features.PAY_CAP_DAYS)) if family=="days_to_pay" else value


def external_evaluation(artifact,held,family):
    model=learn.fitted(artifact);pairs=[]
    for row in held:
        value=numeric_prediction(artifact,model,row,family)
        if value is not None:pairs.append((row,float(value)))
    if len(pairs)<10:raise ValueError("independent holdout scored fewer than ten rows")
    labels=[r["y"] for r,_ in pairs];values=[v for _,v in pairs]
    with localcontext() as context:
        context.prec=60
        if artifact["task"]=="classification":
            if len(set(labels))!=2:raise ValueError("independent holdout needs both classes")
            if any(not 0<=v<=1 for v in values):raise ValueError("invalid probability")
            prior=float(artifact["baseline"]["value"])
            model_brier=learn.brier(labels,values);base=learn.brier(labels,[prior]*len(labels))
            independent=sum((Decimal(str(y))-Decimal(str(v)))**2 for y,v in zip(labels,values))/len(labels)
            if abs(independent-Decimal(str(model_brier)))>Decimal("1e-10"):raise ArithmeticError("independent Brier verification failed")
            metrics={"auc":dec(learn.auc(labels,values),6),"brier":dec(model_brier,6),"baseline_brier":dec(base,6),"beats_baseline":model_brier<base}
        else:
            if family=="demand":baseline=[demandfit.naive(artifact["baseline"]["kind"],r) for r,_ in pairs]
            elif family=="days_to_pay":baseline=[r["prior_mean_days"] for r,_ in pairs]
            else:baseline=[artifact["baseline"]["train_mean"]]*len(pairs)
            error=learn.mae(labels,values);base=learn.mae(labels,baseline)
            independent=sum(abs(Decimal(str(y))-Decimal(str(v))) for y,v in zip(labels,values))/len(labels)
            if abs(independent-Decimal(str(error)))>Decimal("1e-8"):raise ArithmeticError("independent MAE verification failed")
            band=artifact["calibration"].get("baseline",artifact["calibration"]) if family=="days_to_pay" and not artifact["beats_baseline"] else artifact["calibration"]
            q10,q90=band["q10"],band["q90"]
            covered=0
            for row,point in pairs:
                scale=max(float(row[artifact["calibration"]["scale"]]),1.0) if artifact["calibration"].get("scale") else 1.0
                low,high=max(0,point+q10*scale),max(0,point+q90*scale)
                if family=="days_to_pay":low,high=min(low,features.PAY_CAP_DAYS),min(high,features.PAY_CAP_DAYS)
                covered+=low<=row["y"]<=high
            band_served=family!="delivery_time" or artifact["beats_baseline"]
            metrics={"mae":dec(error,6),"baseline_mae":dec(base,6),"empirical_interval80_coverage":dec(covered/len(pairs),6) if band_served else None,
                "interval_status":"served_band_measured" if band_served else "NOT_SERVED_BASELINE_HAS_NO_BAND","beats_baseline":error<base}
    return {"counts":len(pairs),"unscored":len(held)-len(pairs),"metrics":metrics,"used_for_fit":False,"used_for_calibration":False,"used_for_model_or_threshold_selection":False}


def credit_recommendations(frame,query):
    """Pure donor C12 recommendation, separately certified using exact source fractions."""
    from fractions import Fraction
    from . import predictive_credit as credit
    policy=query.credit_policy
    if policy is None:return []
    values=policy.model_dump(exclude={"reference","effective_from"})
    cutoff=date.fromisoformat(query.as_of)
    result=credit.propose(frame,cutoff,values)
    invoices=[r for r in frame["invoice"] if r["issued_at"] is not None and r["issued_at"]<=query.as_of]
    due=[r for r in invoices if r["due_at"] is not None and r["due_at"]<query.as_of]
    def is_late(row):return row["paid_at"] is None or row["paid_at"]>row["due_at"]
    base=Fraction(sum(is_late(r) for r in due)+1,len(due)+2)
    start=(credit.months_back(cutoff,policy.sales_window_months)+timedelta(days=1)).isoformat()
    for proposal in result["proposals"]:
        rows=[r for r in invoices if r["customer_id"]==proposal["customer_id"]]
        own=[r for r in due if r["customer_id"]==proposal["customer_id"]]
        probability=(sum(is_late(r) for r in own)+2*base)/(len(own)+2)
        monthly=sum((Fraction(Decimal(str(r["total"]))) for r in rows if start<=r["issued_at"]<=query.as_of),Fraction(0))/policy.sales_window_months
        risk=max(Fraction(0),1-probability/Fraction(policy.max_late_risk))
        raw=monthly*Fraction(policy.months_of_sales_cover)*risk
        unit=Fraction(policy.rounding);multiple=raw/unit
        proposed=min(Fraction(policy.max_limit),max(Fraction(policy.min_limit),(multiple.numerator//multiple.denominator)*unit))
        expected={"monthly_sales":str(monthly),"p_late":str(probability),"risk_factor":str(risk),"raw_limit":str(raw),"proposed_limit":str(proposed)}
        if proposal["exact"]!=expected or Fraction(proposal["proposed_limit"])!=proposed:
            raise ArithmeticError("independent credit policy/rounding certificate failed")
    summary={"kind":"credit_policy_summary","policy_reference":policy.reference,"policy_effective_from":policy.effective_from,
        "policy_sha256":hashlib.sha256(canonical(policy.model_dump()).encode()).hexdigest(),"as_of":query.as_of,"currency":query.currency,
        "applied":False,"basis":"explicit_policy_and_observed_late_rate_not_a_new_fitted_credit_score",
        "matched_proposals":len(result["proposals"]),"returned_proposals":min(len(result["proposals"]),query.max_predictions),
        "omitted_proposals":max(0,len(result["proposals"])-query.max_predictions),"skipped_entities":len(result["skipped"]),
        "verification":"independent_exact_fraction_policy_and_floor"}
    return [summary,*({"kind":"credit_limit_recommendation","applied":False,"recommendation":canonical(p)} for p in result["proposals"][:query.max_predictions])]


def sales_series(frame,query):
    from fractions import Fraction
    from .predictive_common import month_index,last_complete_month
    start=month_index(date.fromisoformat(query.sales_history_start+"-01"))
    end=last_complete_month(date.fromisoformat(query.as_of))
    if not 30<=end-start+1<=120:raise ValueError("sales trend requires30..120 complete declared months")
    monthly={}
    aggregate=query.sales_value_basis=="confirmed_monthly_sales_aggregate"
    for row in frame["monthly_sales"] if aggregate else frame["invoice"]:
        stamp=row["period"]+"-01" if aggregate else row["issued_at"]
        if stamp>query.as_of:continue
        month=month_index(date.fromisoformat(stamp))
        if start<=month<=end:
            if aggregate and month in monthly:raise ValueError("duplicate monthly aggregate;no silent summation")
            monthly[month]=monthly.get(month,Fraction(0))+Fraction(Decimal(str(row["amount"] if aggregate else row["subtotal"])))
    months=list(range(start,end+1))
    if set(monthly)!=set(months):raise ValueError("missing complete sales months;implicit zero fill forbidden")
    return months,[monthly[m] for m in months]


def trend_point(method,values,step):
    # Same R4 monthly candidate math already admitted by the cash-flow feature;
    # independent normal-equation and centered exact-rational solutions agree.
    from .prediction import _point
    point=_point(method,values,step,False,12)
    if point!=_point(method,values,step,True,12):raise ArithmeticError("independent trend coefficient verification failed")
    return point


def trend_external_evaluation(artifact,months,values):
    from fractions import Fraction
    if months[-6:]!=artifact["external_months"]:raise ValueError("independent trend holdout must match frozen forecast calendar")
    history=[Fraction(v) for v in artifact["evaluation_fit_values"]]
    baseline=artifact["baseline"];method=artifact["served"]
    errors=[];base_errors=[];covered=0;by_horizon=[]
    for step,actual in enumerate(values[-6:],1):
        point=trend_point(method,history,step);base=trend_point(baseline,history,step)
        low,high=(Fraction(v) for v in artifact["calibration"][str(step)])
        error=abs(actual-point);base_error=abs(actual-base)
        errors.append(error);base_errors.append(base_error);hit=point+low<=actual<=point+high;covered+=hit
        by_horizon.append({"horizon":step,"absolute_error_exact":str(error),"baseline_error_exact":str(base_error),"inside_empirical_band":hit})
    from .prediction import _text
    return {"counts":6,"unscored":0,"metrics":{"mae":_text(sum(errors)/6),"baseline_mae":_text(sum(base_errors)/6),
        "beats_baseline":sum(errors)<sum(base_errors),"empirical_interval80_coverage":_text(Fraction(covered,6))},
        "by_horizon":by_horizon,"used_for_fit":False,"used_for_calibration":False,"used_for_model_or_threshold_selection":False}


def fit_sales_trend(raw,query):
    from fractions import Fraction
    from .prediction import _text
    from .predictive_labour import conformal_radius
    from .predictive_common import month_label
    frame,source_kind=parse_snapshot(raw,query);months,values=sales_series(frame,query);n=len(values)
    methods=("train_mean","recent_mean","linear_trend","seasonal_naive")
    def selection_error(method):return sum(abs(values[n-18+step-1]-trend_point(method,values[:n-18],step)) for step in range(1,7))/6
    scores={name:selection_error(name) for name in methods};served=min(methods,key=lambda name:(scores[name],methods.index(name)))
    baseline=min(("recent_mean","seasonal_naive"),key=lambda name:scores[name])
    calibration={}
    for step in range(1,7):
        residuals=[values[target]-trend_point(served,values[:target-step+1],step) for target in range(n-12,n-6)]
        # Reuse the donor finite-sample central80% absolute-residual rank,
        # preserving exact fractions. Six points cannot justify interpolated tails.
        radius,_=conformal_radius(residuals)
        calibration[str(step)]=[str(-radius),str(radius)]
    artifact={"task":"monthly_sales_trend","model":"sales_trend","recipe_digest":recipe_digest(),"served":served,"baseline":baseline,
        "evaluation_fit_values":[str(v) for v in values[:-6]],"external_months":months[-6:],"calibration":calibration,
        "future_fit_values":[str(v) for v in values],"months":months,"selection_mae":{k:str(v) for k,v in scores.items()},
        "selection_rows":6,"calibration_rows":6,"external_rows":6,"basis":query.sales_value_basis,"band_method":"finite_sample_absolute_residual_rank_80"}
    artifact["model_version"]="sales_trend-"+hashlib.sha256(canonical(artifact).encode()).hexdigest()[:24]
    evaluation=trend_external_evaluation(artifact,months,values)
    summary={"kind":"predictive_model_evaluation","family":"sales_trend","as_of":query.as_of,"source_kind":source_kind,"currency":query.currency,
        "sales_value_basis":query.sales_value_basis,"model_version":artifact["model_version"],"recipe_sha256":artifact["recipe_digest"],
        "artifact_sha256":hashlib.sha256(canonical(artifact).encode()).hexdigest(),"training_rows":n-18,"selection_rows":6,"calibration_rows":6,
        "external_holdout_rows":6,"external_evaluation":canonical(evaluation),"served":served,"baseline":baseline,
        "adoption":"NOT_ADOPTED_REQUEST_LOCAL_ANALYSIS","future_outcome":"NOT_VERIFIABLE_BY_RECOMPUTATION",
        "quality":"BENCHMARK_ONLY_ORGANIZATION_VALIDATION_REQUIRED","warning":"six-point_external_holdout;empirical_bands_not_guaranteed_80_percent"}
    rows=[summary]
    for step in range(1,query.horizon+1):
        point=trend_point(served,values,step);low,high=(Fraction(v) for v in calibration[str(step)])
        before=values[n+step-1-12];delta=point-before
        signal="conditional_growth" if point+low>before else "conditional_decline" if point+high<before else "uncertain"
        rows.append({"kind":"sales_trend_projection","period":month_label(months[-1]+step),"currency":query.currency,"horizon_months":step,
            "point_exact":str(point),"point_approx":_text(point),"interval80_lower_exact":str(point+low),"interval80_upper_exact":str(point+high),
            "interval_method":"finite_sample_absolute_residual_rank;central_80_not_equal_tail_quantiles",
            "same_month_prior_year_exact":str(before),"change_exact":str(delta),"change_pct_exact":str(delta/before*100) if before>0 else None,
            "manager_signal":signal,"signal_basis":"forecast_interval_vs_uploaded_same_month_prior_year;not_causal_or_guaranteed",
            "model_version":artifact["model_version"],"applied":False})
    return {"rows":rows,"missing_fields":[]},artifact,evaluation


def fit_and_score(raw,query,*,for_decisions=False):
    if for_decisions and query.family=="sales_trend":raise ValueError("sales trend is not a decision input")
    if query.family=="sales_trend":return fit_sales_trend(raw,query)
    frame,source_kind=parse_snapshot(raw,query);built=build_examples(frame,query)
    artifact,held,boundary,fit_rows=fit_model(built,query)
    evaluation=external_evaluation(artifact,held,query.family)
    if query.result_mode=="evaluation_only":predictions,skipped=[],[]
    elif artifact["task"]=="classification":predictions,skipped=scoring._classify(query.family,artifact,built["live"])
    else:predictions,skipped=scoring._regress(query.family,artifact,built["live"],query.horizon,frame)
    if not predictions and query.result_mode!="evaluation_only":raise ValueError("no scorable live entities;no invented predictions")
    train,calibration,internal_test=learn.time_split(fit_rows)
    split={"train_end":str(max(r["_t"] for r in train)),"train_labels_known_before":str(min(r["_t"] for r in calibration)),
           "calibration_end":str(max(r["_t"] for r in calibration)),"test_start":str(min(r["_t"] for r in internal_test)),"external_start":str(boundary)}
    summary={"kind":"predictive_model_evaluation","family":query.family,"as_of":query.as_of,"source_kind":source_kind,
        "model_version":artifact["model_version"],"artifact_sha256":hashlib.sha256(canonical(artifact).encode()).hexdigest(),"recipe_sha256":artifact["recipe_digest"],
        "training_rows":len(train),"calibration_rows":len(calibration),"internal_test_rows":len(internal_test),"external_holdout_rows":len(held),
        "external_evaluation":canonical(evaluation),"split_proof":canonical(split),"internal_metrics":canonical(artifact["metrics"]),
        "served":artifact.get("served","fitted_model" if artifact["beats_baseline"] else "prior_or_mean_baseline"),
        "matched_predictions":len(predictions),"returned_predictions":min(query.max_predictions,len(predictions)),"omitted_predictions":max(0,len(predictions)-query.max_predictions),
        "unscored_entities":len(skipped),"adoption":"NOT_ADOPTED_REQUEST_LOCAL_ANALYSIS","future_outcome":"NOT_VERIFIABLE_BY_RECOMPUTATION"}
    summary["prediction_status"]="NOT_REQUESTED_EVALUATION_ONLY" if query.result_mode=="evaluation_only" else "RETURNED_BOUNDED_ESTIMATES"
    if query.family=="demand":
        summary.update(forecast_horizon_months=query.horizon,inventory_source_entities=len(frame["stock"]),
            future_horizon_validation="one_step_holdout_only;recursive_multi_step_accuracy_NOT_RUN" if query.horizon>1 else "one_step_external_holdout",
            interval_method="one_step_residual_bands;sqrt_horizon_widening_is_heuristic_not_multi_step_calibration")
    if "model_admission" in artifact:summary["model_admission"]=canonical(artifact["model_admission"])
    if query.settlement_basis=="dated_invoice_full_clearing":summary["population_scope"]="dated_full_clearing_document_cohort_only;not_full_AR_or_partial_payment_accounting"
    if built.get("dropped"):summary["omitted_features"]=canonical(built["dropped"])
    coverage=evaluation["metrics"].get("empirical_interval80_coverage")
    summary["quality_status"]="OUTER_HOLDOUT_UNDER_NOMINAL_NOT_QUALITY_READY" if coverage is not None and Decimal(coverage)<Decimal("0.8") else "BENCHMARK_ONLY_NOT_ORGANIZATION_ACCEPTANCE"
    rows=[summary,*({"kind":"prediction","family":query.family,"as_of":query.as_of,"model_version":artifact["model_version"],"prediction":canonical(p)} for p in predictions[:query.max_predictions])]
    rows.extend(credit_recommendations(frame,query))
    if for_decisions:
        metrics=evaluation["metrics"]
        coverage=metrics.get("empirical_interval80_coverage")
        admitted=(artifact["beats_baseline"] and metrics["beats_baseline"] and not evaluation["unscored"] and not skipped
                  and (artifact["task"]=="classification" or coverage is not None and Decimal(coverage)>=Decimal("0.8")))
        if not admitted:raise ValueError("decision_model_quality_gate_failed:"+query.family)
        return {"status":"ok","fallback_used":False,"model_version":artifact["model_version"],"predictions":predictions,
                "source":{"mode":"views","source_sha256":hashlib.sha256(raw).hexdigest()},
                "evidence":{"as_of":query.as_of,"currency":query.currency,"horizon":query.horizon,
                            "artifact_sha256":summary["artifact_sha256"],"recipe_sha256":artifact["recipe_digest"],
                            "outer_evaluation":evaluation,"population":len(predictions),"adoption":"NOT_ADOPTED"}}
    return {"rows":rows,"missing_fields":[]},artifact,evaluation


def analyze_learned(raw,query,*,readback=False):
    # Each governed reader recomputes from its own pinned bytes. R4 regression
    # certifies fit/score against a separate Decimal solve; external metrics
    # additionally use an independent Decimal traversal. No future truth claim.
    del readback
    try:return fit_and_score(raw,query)[0]
    except (PredictiveRefusal,Refusal) as error:raise ValueError(str(error)) from error


def analyze_labelled_classification(raw,query,*,readback=False):
    """Wire donor tabular selection/calibration to the existing pinned readers.

    Request-local only. A source outcome observed after a split cannot enter
    its training prefix. No fitting/evaluation is triggered by importing this
    function, and no weights, worker, adoption or persistent registry is added.
    """
    from . import predictive_tabular as tabular
    from .delimited_data import _table_rows, MAX_ROWS, MAX_COLUMNS
    del readback
    try:
        source=_table_rows(raw,query.delimiter,query.data_format,query.sheet);names=next(source,[])
        needed={query.entity_column,query.observed_column,query.outcome_available_column,query.label_column,*query.feature_columns}
        if len(names)>MAX_COLUMNS or len(set(names))!=len(names) or not needed<=set(names):raise ValueError("unambiguous declared classification columns required")
        cutoff=date.fromisoformat(query.as_of);labelled=[];live=[];seen=set();future=0;censored=0
        for index,cells in enumerate(source,1):
            if index>MAX_ROWS or len(cells)!=len(names) or any(not isinstance(value,str) or len(value)>256 for value in cells):
                raise ValueError("bounded rectangular classification source required")
            row=dict(zip(names,cells,strict=True));entity=row[query.entity_column]
            if not entity.strip() or len(entity)>128 or entity in seen:raise ValueError("unique explicit classification entities required;no cross-split duplicate entities")
            seen.add(entity)
            stamp=row[query.observed_column];observed=date.fromisoformat(stamp)
            if observed.isoformat()!=stamp:raise ValueError("canonical source observation date required")
            if observed>cutoff:future+=1;continue
            for name in query.feature_columns:
                try:number=Decimal(row[name])
                except ArithmeticError:continue  # bounded categorical source cell
                if (not number.is_finite() or abs(number)>Decimal("1e18") or len(number.as_tuple().digits)>40
                        or not -18<=number.as_tuple().exponent<=18):raise ValueError("finite bounded numeric classification feature required")
            sample={"_id":entity,"_entity":entity,"_t":observed}
            sample.update({"f:"+name:row[name] for name in query.feature_columns})
            value=row[query.label_column];available=row[query.outcome_available_column]
            if value=="":
                if available!="":raise ValueError("outcome date without source label")
                live.append(sample);continue
            if value not in {query.positive_label,query.negative_label}:raise ValueError("unknown classification label;no inferred positive class")
            day=date.fromisoformat(available)
            if day.isoformat()!=available or day<observed:raise ValueError("actual ordered label availability date required")
            if day>cutoff:
                censored+=1;live.append(sample);continue
            labelled.append(dict(sample,y=1.0 if value==query.positive_label else 0.0,_label_t=day))
        fit,held,boundary=held_out_split(labelled)
        built={"labelled":fit,"live":live,"candidates":list(query.feature_columns),"positive":query.positive_label,
               "split":"time_with_label_maturity","counts":{"labelled":len(fit)}}
        minimums={"labelled":200,"train_positive":20,"train_negative":20,"calibration_positive":5,"calibration_negative":5,"test_positive":5,"test_negative":5}
        artifact=tabular.train(built,"classification",minimums)
        prepared=artifact["prepared"]
        encoded_held=[tabular.encode(row,prepared) for row in held]
        evaluation=external_evaluation(artifact,encoded_held,"tabular")
        admitted=bool(artifact["beats_baseline"] and evaluation["metrics"]["beats_baseline"] and not evaluation["unscored"])
        digest=hashlib.sha256(raw+canonical(query.model_dump()).encode()+recipe_digest().encode()).hexdigest()
        predictions=[];skipped=[]
        if admitted:
            # Use generic classification scoring; do not attach synthetic ERP
            # context fields expected by the churn/lead/account-specific views.
            predictions,skipped=scoring._classify("tabular",artifact,[tabular.encode(row,prepared) for row in live])
        summary={"kind":"labelled_classification_analysis","purpose":query.purpose,"source_sha256":hashlib.sha256(raw).hexdigest(),
                 "recipe_sha256":recipe_digest(),"model_version":"tabular-"+digest[:24],"as_of":query.as_of,
                 "label_reference":query.label_reference,"positive_label":query.positive_label,"negative_label":query.negative_label,
                 "outer_holdout_start":str(boundary),"outer_holdout_rows":len(held),"outer_evaluation":canonical(evaluation),
                 "internal_metrics":canonical(artifact["metrics"]),"selected_features":canonical(sorted(prepared)),
                 "candidate_status":"HOLDOUT_ADMITTED_REQUEST_LOCAL_NOT_ADOPTED" if admitted else "REJECTED_NO_ESTIMATES",
                 "future_observations_excluded":future,"outcomes_after_cutoff_censored":censored,"unscored_entities":len(skipped),
                 "matched_predictions":len(predictions),"returned_predictions":min(query.max_predictions,len(predictions)),
                 "omitted_predictions":max(0,len(predictions)-query.max_predictions),"authority":"existing_owned_source_only",
                 "adoption":"NOT_ADOPTED","future_outcome":"NOT_VERIFIABLE_BY_RECOMPUTATION"}
        return {"rows":[summary,*({"kind":"labelled_classification_prediction","prediction":canonical(row)} for row in predictions[:query.max_predictions])],"missing_fields":[]}
    except (PredictiveRefusal,Refusal) as error:raise ValueError(str(error)) from error


def _enterprise_links(frame,query):
    """Reject lost or ambiguous source links before donor helpers can skip them."""
    named={"product_id","customer_id","supplier_id","department","unit_id","feature_code","country","indicator","account_id","order_id","invoice_id","payment_id"}
    for table,rows in frame.items():
        for row in rows:
            if any(not isinstance(value,str) or not value.strip() for key,value in row.items() if key in named):
                raise ValueError("explicit named organization source roles required")
            if "status" in row and (not isinstance(row["status"],str) or not row["status"].strip()):raise ValueError("explicit source document status required")
            if table=="bill" and row["issued_at"] is None:raise ValueError("supplier bill observation date required")
    if query.operation in {"organization.decisions","organization.risk-review"} and any(str(row["status"]).lower() in {"cancelled","canceled","void","voided","draft","rejected"} for row in frame.get("invoice",[])):
        raise ValueError("decision/risk snapshot must explicitly exclude non-posted invoices;no silent inclusion")
    def linked(table,key,parent):
        targets={row["id"] for row in frame.get(parent,[])}
        for row in frame.get(table,[]):
            if row[key] not in targets:raise ValueError("unresolved organization source relationship: "+table+"."+key)
    for table,key,parent in (("invoice_line","invoice_id","invoice"),
            ("payment_allocation","payment_id","payment"),("payment_allocation","invoice_id","invoice"),
            ("shipment","order_id","sales_order"),("journal_entry","account_id","account"),
            ("order_invoice_link","order_id","sales_order"),("order_invoice_link","invoice_id","invoice")):
        if table in frame:linked(table,key,parent)
    for table in ("order_line","delivery_line"):
        if table in frame:linked(table,"order_id","sales_order")
    for table in ("invoice","sales_order","payment"):
        if table in frame and "customer" in frame:linked(table,"customer_id","customer")
    for name in ("invoice","sales_order"):
        for row in frame.get(name,[]):
            start=row["issued_at" if name=="invoice" else "ordered_at"]
            for key in (("due_at","paid_at") if name=="invoice" else ("promised_at",)):
                if row[key] is not None and row[key]<start:raise ValueError("organization document chronology invalid")
    pairs=set()
    for row in frame.get("payment_allocation",[]):
        pair=(row["payment_id"],row["invoice_id"])
        if pair in pairs or Decimal(str(row["amount"]))<=0:raise ValueError("positive unambiguous payment allocations required")
        pairs.add(pair)
    if "payment" in frame:
        payments={row["id"]:row for row in frame["payment"]}
        invoices={row["id"]:row for row in frame.get("invoice",[])}
        totals={}
        for row in frame.get("payment_allocation",[]):
            pay=payments[row["payment_id"]];inv=invoices[row["invoice_id"]]
            if pay["customer_id"]!=inv["customer_id"] or pay["received_at"]<inv["issued_at"]:raise ValueError("allocation party/date conflict")
            totals[pay["id"]]=totals.get(pay["id"],Decimal(0))+Decimal(str(row["amount"]))
        if any(total>Decimal(str(payments[key]["amount"])) for key,total in totals.items()):raise ValueError("payment overallocated")
    # Decision heuristics are not signed-credit accounting. Refuse that case
    # here instead of silently clamping a credit note to zero open balance.
    if query.operation=="organization.decisions" and any(Decimal(str(row["total"]))<0 for row in frame.get("invoice",[])):
        raise ValueError("signed credit notes require the existing settlement analysis")


def _process_gaps(frame,cutoff):
    orders={row["id"]:row for row in frame["sales_order"]}
    invoices={row["id"]:row for row in frame["invoice"]}
    shipped={};linked={};pairs=set()
    for row in frame["shipment"]:
        day=row["shipped_at"]
        if day is not None and day<orders[row["order_id"]]["ordered_at"]:raise ValueError("shipment predates order")
        if day is not None and day<=cutoff:shipped.setdefault(row["order_id"],[]).append(row["id"])
    for row in frame["order_invoice_link"]:
        pair=(row["order_id"],row["invoice_id"])
        if pair in pairs:raise ValueError("duplicate explicit order/invoice relationship")
        pairs.add(pair)
        order=orders[row["order_id"]];invoice=invoices[row["invoice_id"]]
        if order["customer_id"]!=invoice["customer_id"] or invoice["issued_at"]<order["ordered_at"]:
            raise ValueError("order/invoice party or chronology conflict")
        if invoice["issued_at"]<=cutoff and invoice["status"] not in {"cancelled","canceled","void","voided","draft","rejected"}:
            linked.setdefault(row["order_id"],[]).append(invoice["id"])
    gaps=[]
    for key,order in sorted(orders.items()):
        if order["ordered_at"]>cutoff or order["status"]=="cancelled":continue
        if order["promised_at"] is not None and order["promised_at"]<cutoff and key not in shipped:
            gaps.append({"code":"PROMISE_PASSED_NO_DATED_SHIPMENT","order_id":key,"promised_at":order["promised_at"]})
        if key in shipped and key not in linked:
            gaps.append({"code":"SHIPPED_NO_EXPLICIT_INVOICE_LINK","order_id":key,"shipment_ids":sorted(shipped[key])})
    return gaps


def _labour_snapshot(frame,cutoff):
    from . import predictive_labour as labour
    from .predictive_common import month_index
    from fractions import Fraction
    units={row["unit_id"]:row for row in frame["units"]}
    if len(units)!=len(frame["units"]) or not units:raise ValueError("unique nonempty production unit source required")
    for row in frame["units"]:
        if not isinstance(row["unit_id"],str) or not row["unit_id"].strip() or row["time"] is None:raise ValueError("dated identified production units required")
    specs=set()
    for row in frame["specifications"]:
        pair=(row["unit_id"],row["feature_code"])
        if row["unit_id"] not in units or pair in specs:raise ValueError("unambiguous linked production specifications required")
        specs.add(pair)
    for row in frame["hours"]:
        if row["unit_id"] not in units or not isinstance(row["department"],str) or not row["department"].strip() or Decimal(str(row["hours"]))<0:
            raise ValueError("explicit linked nonnegative department hours required")
    completed={key for key,row in units.items() if row["time"]<=cutoff.isoformat()}
    booked={row["unit_id"] for row in frame["hours"]}
    if completed-booked:raise ValueError("completed unit with unknown hours;no implicit zero labour")
    built=labour.build(frame,cutoff);cap=labour.capacity(built,cutoff)
    if not cap["departments"] or any(not item["recent"]["booking_units"] or not item["prior"]["booking_units"] for item in cap["departments"].values()):
        raise ValueError("both comparison windows need actual department hour bookings")
    # Keep donor calendar/window semantics, but financial-like hour totals and
    # ratios are formed from source Decimal and independently checked Fraction.
    # Rounded display never feeds the decision rule.
    end=month_index(cutoff);width=cap["window_months"]
    for department,windows in cap["departments"].items():
        for label,lower,upper in (("recent",end-width+1,end),("prior",end-2*width+1,end-width)):
            keys={key for key in completed if lower<=month_index(date.fromisoformat(units[key]["time"]))<=upper}
            source=[row for row in frame["hours"] if row["unit_id"] in keys and row["department"]==department]
            with localcontext() as context:
                context.prec=80
                total=sum((Decimal(str(row["hours"])) for row in source),Decimal(0))
                control=sum((Fraction(Decimal(str(row["hours"]))) for row in reversed(source)),Fraction())
                if Fraction(total)!=control:raise ValueError("labour exact total cross-check failed")
                stats=windows[label]
                if stats["units"]!=len(keys):raise ValueError("labour completed-unit coverage mismatch")
                stats["hours"]=total
                stats["per_unit"]=total/len(keys) if keys else None
                stats["per_employee_month"]=total/stats["employees"]/width if stats["employees"] else None
    view=labour.capacity_view(cap)
    for department,windows in cap["departments"].items():
        for label,stats in windows.items():
            cell=view["departments"][department][label]
            cell["hours_exact"]=str(Fraction(stats["hours"]))
            cell["hours_per_unit_exact"]=str(Fraction(stats["hours"])/stats["units"]) if stats["units"] else None
            cell["display_basis"]="rounded_2_decimals;exact_rational_fields_preserved"
    return cap,view


def _three_way_snapshot(frame,cutoff):
    from .reconciliation import compare_order_lines
    orders={row["id"]:row for row in frame["sales_order"]}
    invoices={row["id"]:row for row in frame["invoice"]}
    mapping={};pairs=set()
    for row in frame["order_invoice_link"]:
        invoice,order=row["invoice_id"],row["order_id"]
        pair=(invoice,order)
        if pair in pairs or invoice in mapping and mapping[invoice]!=order:raise ValueError("one explicit order per invoice required;no ambiguous line allocation")
        pairs.add(pair);mapping[invoice]=order
        if invoices[invoice]["customer_id"]!=orders[order]["customer_id"] or invoices[invoice]["issued_at"]<orders[order]["ordered_at"]:
            raise ValueError("three-way party/date conflict")
    active={key for key,row in orders.items() if row["ordered_at"]<=cutoff and row["status"]!="cancelled"}
    issued={key for key,row in invoices.items() if row["issued_at"]<=cutoff and row["status"] not in {"cancelled","void","draft","rejected"}}
    if issued-set(mapping):raise ValueError("issued invoice without explicit order relationship;cannot claim complete three-way match")
    order_lines=[];documents=[];receipts=[]
    for row in frame["order_line"]:
        if "unit_price" not in row or row["unit_price"] is None:raise ValueError("explicit order unit prices required;no inferred prices")
        if row["order_id"] in active:order_lines.append((row["order_id"],row["product_id"],row["qty"],row["unit_price"]))
    for row in frame["invoice_line"]:
        invoice=row["invoice_id"]
        if invoice in issued:
            if mapping[invoice] not in active:raise ValueError("active invoice linked to inactive order")
            documents.append((invoice,mapping[invoice],row["product_id"],row["qty"],row["unit_price"]))
    for row in frame["delivery_line"]:
        if row["delivered_at"] is None or row["delivered_at"]<orders[row["order_id"]]["ordered_at"]:raise ValueError("actual dated delivery lines required")
        if row["delivered_at"]<=cutoff:
            if row["order_id"] not in active:raise ValueError("delivery linked to inactive order")
            receipts.append((row["order_id"],row["product_id"],row["qty"]))
    if not documents and not receipts:raise ValueError("no dated document or receipt in three-way scope")
    return compare_order_lines(order_lines,documents,receipts)


def analyze_enterprise(raw,query,*,readback=False,financial_observations=None,financial_receipts=None):
    # Bounded source digits/products/row counts fit this context. Never change
    # the process-wide Decimal context shared by unrelated tenant requests.
    with localcontext() as context:
        context.prec=100
        return _analyze_enterprise(raw,query,readback=readback,financial_observations=financial_observations,financial_receipts=financial_receipts)


def _analyze_enterprise(raw,query,*,readback=False,financial_observations=None,financial_receipts=None):
    """Canonical readers independently reopen bytes; no model/worker/network adoption.

    Recomputing a scenario verifies a calculation, never its future outcome or
    causal interpretation. Recommendations are data for review, not actions.
    """
    from . import predictive_decisions as decisions, predictive_scenario as scenario, predictive_macro as macro
    try:
        frame,source_kind=parse_snapshot(raw,query)
        _enterprise_links(frame,query)
        cutoff=date.fromisoformat(query.as_of)
        details={};items=[]
        if query.operation=="organization.three-way-match":
            items=_three_way_snapshot(frame,query.as_of)
            details={"basis":"explicit_order_invoice_delivery_relationships;actual_delivery_not_shipped_status",
                     "exceptions":"overlapping_controls_not_additive_ledger_differences","quantity_basis":query.quantity_basis}
        elif query.operation=="organization.process-gaps":
            if query.process_mode=="source_links":items=_process_gaps(frame,query.as_of)
            else:
                from .reconciliation import shipment_date_gaps
                items=shipment_date_gaps(frame["sales_order"],frame["shipment"],query.as_of,mode=query.process_mode,threshold_days=query.calendar_days_threshold,confirmed_only=query.confirmed_only)
            basis = {
                "shipment_status_no_date": "current_shipment_status_missing_ship_date;no_inferred_shipping_or_delivery_date",
                "status_mismatch": "current_order_status_vs_recorded_ship_dates_through_as_of;no_historical_status_inferred",
            }.get(query.process_mode, "explicit_order_invoice_links_and_dated_shipments;source_snapshot_only")
            details={"basis":basis,"process_mode":query.process_mode}
        elif query.operation == "organization.customer-profit":
            from .reconciliation import customer_gross_profit

            items, details = customer_gross_profit(frame, query, readback=readback)
        elif query.operation=="organization.efficiency":
            cap,view=_labour_snapshot(frame,cutoff)
            ctx=decisions.Context(frame,cutoff,labour=cap)
            items=decisions._department_hours_trend(ctx)
            exact_flags=set()
            for department,windows in cap["departments"].items():
                recent,prior=windows["recent"],windows["prior"]
                if min(recent["booking_units"],prior["booking_units"])<decisions.POLICY["efficiency_min_units"] or not prior["hours"]:continue
                ratio=(Fraction(recent["hours"])*prior["units"])/(Fraction(prior["hours"])*recent["units"])-1
                if ratio>=Fraction(decisions.POLICY["efficiency_trend_min_pct"]):exact_flags.add(department)
            if exact_flags!={item["id"] for item in items}:raise ValueError("labour trend Fraction/Decimal policy comparison mismatch")
            details={"capacity":view,"rule_version":decisions.rules_version(),
                     "basis":"booked_completed_unit_hours;Decimal_totals_Fraction_crosscheck;not_mix_adjusted_or_causal"}
        elif query.operation=="organization.decisions":
            # Only actual model computations over these same authorized bytes;
            # never caller-supplied probabilities or a truncated source page.
            model_results={model.family:fit_and_score(raw,model,for_decisions=True) for model in validated_decision_queries(query)}
            items,domains=decisions.evaluate(decisions.Context(frame,cutoff),query.domains,model_results)
            details={"domains":domains,"rule_version":decisions.rules_version(),
                     "policy_status":"versioned_donor_review_heuristics_not_organization_approved",
                     "execution":"REVIEW_ONLY_NO_ACTION_PERFORMED",
                     "model_results":{name:result["evidence"]|{"model_version":result["model_version"]} for name,result in model_results.items()},
                     "model_input_status":"SAME_PINNED_SNAPSHOT_HOLDOUT_ADMITTED" if model_results else "NOT_REQUESTED_FACT_REVIEW_ONLY"}
            if query.review_mode=="financial_oversight":
                from .reconciliation import financial_oversight_findings
                if financial_observations is None or financial_receipts is None:raise ValueError("canonical financial observations and source receipts required")
                if sum(len(value.get("rows",[])) for value in financial_observations.values())>MAX_TOTAL_ROWS:
                    raise ValueError("combined financial observation row budget exceeded;no silent truncation")
                projection=financial_oversight_findings({name:value for name,value in financial_observations.items() if name!="forecast"},sources={name:value for name,value in financial_receipts.items() if name!="forecast"})
                forecast=financial_observations.get("forecast")
                forecast_state="NOT_PROVIDED" if forecast is None else "ANALYSIS_REFUSED" if forecast.get("missing_fields") or not forecast.get("rows") else "CONDITIONAL_ESTIMATE_NOT_VERIFIED_FUTURE"
                projection["summary"]["forecast"]=forecast_state
                projection["coverage"]["forecast"]={"state":forecast_state,"assurance":"conditional_data_based_projection_not_financial_truth"}
                if forecast_state!="CONDITIONAL_ESTIMATE_NOT_VERIFIED_FUTURE":
                    projection["coverage"]["status"]="incomplete";projection["summary"]["status"]="incomplete"
                details.update(financial_oversight=projection["summary"],financial_coverage=projection["coverage"],financial_period_start=query.financial_period_start,
                               independent_verification="REQUIRED_BY_PARENT_BRAIN_NOT_SELF_CERTIFIED",forecast_status=forecast_state)
                review_items=[{"category":"conditional_model_signal_or_review_rule","component":"model_or_rule_review",
                               "code":item["action"],"source":dict(item["source"],snapshot_sha256=hashlib.sha256(raw).hexdigest(),
                               owner_source_reference=query.source_reference,scope="derived_native_review_not_independent_accounting_control"),
                               "evidence":item,"interpretation":"review_only_not_an_executed_action_or_certain_future_outcome"} for item in items]
                items=[*projection["findings"],*review_items]
                if forecast_state=="CONDITIONAL_ESTIMATE_NOT_VERIFIED_FUTURE":
                    items.extend({"component":"forecast","category":"conditional_forecast","source":financial_receipts["forecast"],"row_index":index,"evidence":row} for index,row in enumerate(forecast["rows"]))
                # Rank the complete population before applying the existing
                # output cap:neutral ledger rows must not hide a later mismatch.
                priority={"exact_discrepancy":0,"risk_observation":1,"conditional_model_signal_or_review_rule":2,"conditional_forecast":3,"observation":4}
                items.sort(key=lambda item:(priority.get(item.get("category"),5),str(item.get("component","")),
                                            str(item.get("code","")),item.get("row_index",-1)))
                details["financial_finding_order"]="exact_discrepancies_then_risk_then_review_signals_then_forecasts_then_neutral;not_ranking_different_currencies_or_units_by_amount"
        elif query.operation=="organization.risk-review":
            from . import predictive_detect as detect
            if query.risk_mode=="duplicate_supplier_bills":
                if any(row.get("currency")!=query.currency or not row["supplier_id"] or not row["number"] for row in frame["bill"]):
                    raise ValueError("explicit supplier,document number and bill currency required")
                result=detect.duplicate_bills(frame,cutoff,query.duplicate_window_days)
                items=result.pop("duplicates")
            elif query.risk_mode=="purchase_spikes":
                result=detect.purchase_spikes(frame,cutoff)
                items=result.pop("scored")
                if not items:raise ValueError("no purchase histories support spike analysis")
            elif query.risk_mode=="invoice_anomalies":
                result=features.fraud(frame,cutoff)
                learn.require(result["counts"],features.SPECS["fraud"]["minimums"])
                reference_scores = sorted(Decimal(str(row["z"])) for row in result["labelled"])
                reference_count = len(reference_scores)
                items = []
                for row in result["live"]:
                    score = Decimal(str(row["z"]))
                    tail_count = reference_count - bisect_left(reference_scores, score)
                    items.append({
                        "invoice_id": row["_id"], "z": str(row["z"]), "flagged": score >= query.anomaly_threshold,
                        "reference": row["reference"], "reference_median": str(row["reference_median"]),
                        "amount": str(row["total"]), "currency": row["currency"],
                        "empirical_upper_tail_count": tail_count,
                        "empirical_upper_tail_fraction": str(Fraction(tail_count, reference_count)),
                    })
                result = {
                    "counts": result["counts"], "threshold": str(query.anomaly_threshold),
                    "method": "historical_log_amount_robust_z;no_same_day_leakage",
                    "empirical_upper_tail": {
                        "reference_count": reference_count,
                        "reference_scope": "all_scored_invoices_in_same_snapshot_including_ties_and_self",
                        "interpretation": "descriptive_anomaly_rarity",
                        "fraud_outcome_validation": "NO_GROUND_TRUTH_LABELS",
                    },
                }
            else:
                result=detect.amount_patterns(detect.amount_docs(frame,cutoff,"invoice",None),query.approval_limit)
                items=result.pop("in_band")
                if result["near_limit"]["status"]!="ok":raise ValueError("insufficient source amounts for statistical review")
            details={"risk_mode":query.risk_mode,"analysis":result,"basis":"review_flags_not_fraud_intent_or_calibrated_fraud_probability",
                     "execution":"REVIEW_ONLY_NO_ACTION_PERFORMED"}
        else:
            for row in frame["monthly"]:
                if row["time"] is None or row["time"]>query.as_of or Decimal(str(row["recession"])) not in (0,1) or Decimal(str(row["real_output"]))<=0:
                    raise ValueError("dated historical macro observations required")
            monthly_keys=[row["time"][:7] for row in frame["monthly"]]
            annual_keys=[(row["country"],row["indicator"],str(row["year"])) for row in frame["annual"]]
            if len(set(monthly_keys))!=len(monthly_keys) or len(set(annual_keys))!=len(annual_keys):raise ValueError("duplicate macro observation periods")
            for row in frame["annual"]:
                year=Decimal(str(row["year"]))
                if year!=year.to_integral_value() or not 1<=year<cutoff.year:raise ValueError("completed historical macro years required")
            scope=hashlib.sha256(raw+canonical(query.model_dump(exclude={"customer_profit"})).encode()).hexdigest()
            calibrated=macro.calibrate(frame,query.country,scenario.history_years(frame,cutoff),scope,recipe_digest())
            if not calibrated["recession"]["calibrated"] or not calibrated["inflation"]["calibrated"]:
                raise ValueError("insufficient historical macro calibration;no fabricated fallback")
            inputs=scenario.parse_inputs(query.inflation_pct,query.recession,query.horizon_months,query.baseline_inflation_pct,query.price_passthrough)
            projection=scenario.project(frame,cutoff,inputs,scope,macro=calibrated)
            items=projection.pop("projection")
            projection.pop("artifact",None)
            details={"scenario":projection,"macro_calibration":{"recession":calibrated["recession"],"inflation":calibrated["inflation"]},
                     "basis":"conditional_statistical_scenario_not_causal_prediction",
                     "future_outcome":"NOT_VERIFIABLE_BY_RECOMPUTATION"}
        summary={"kind":"organization_analysis","operation":query.operation,"as_of":query.as_of,"currency":query.currency,
                 "source_kind":source_kind,"source_reference":query.source_reference,"source_sha256":hashlib.sha256(raw).hexdigest(),
                 "recipe_sha256":recipe_digest(),"matched":len(items),"returned":min(query.max_outputs,len(items)),
                 "omitted":max(0,len(items)-query.max_outputs),"details":canonical(details)}
        if query.review_mode=="financial_oversight":
            summary.update(kind="financial_oversight",review_status="incomplete" if details["financial_coverage"].get("status")!="complete" else "recorded_source_review_only",audit_opinion="NOT_PROVIDED",actions_performed=False)
        return {"rows":[summary,*({"kind":"organization_analysis_item","item":canonical(item)} for item in items[:query.max_outputs])],"missing_fields":[]}
    except (PredictiveRefusal,Refusal) as error:raise ValueError(str(error)) from error
