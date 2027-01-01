"""Bounded two-source reconciliation adapted from R4 finrecon._bank_compare.

Pure domain calculation behind existing owned-file reads, never an executor.
Only reciprocal unique references/amount-date candidates are paired. Conflicts
remain exceptions; this is neither a fraud verdict nor a prediction model.
"""
from collections import defaultdict, Counter
from datetime import date
from decimal import Decimal, localcontext
from fractions import Fraction
from hashlib import sha256
import json
import re
import sqlite3
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from app.files.delimited_data import _table_rows, MAX_ROWS, MAX_COLUMNS, _DIGITS


def financial_oversight_findings(observations,*,sources,expected_components=("reconciliation","ledger","receivables","payables","settlement","payroll")):
    """Project existing source observations into a read-only financial review.

    Receipts are citations, not proof of authenticity or independent verification.
    The caller owns source authorization/version/scope checks and execution. This
    projection cannot establish enterprise health, causality, fraud or an audit
    opinion, and never aggregates unlike component balances into a new total.
    """
    from copy import deepcopy
    operations={"reconciliation":"finance.reconcile","ledger":"finance.ledger",
                "receivables":"finance.receivables","payables":"finance.payables",
                "settlement":"finance.settlement","payroll":"finance.payroll-reconciliation"}
    row_modes={"ledger":{"trial_balance","account_balance","net_income","account_movement","income_total","expense_total","expense_account_total","financial_statement","financial_comparison"},
               "receivables":{"document_days","issue_date_ageing","due_date_ageing"},
               "payables":{"document_days","issue_date_ageing","due_date_ageing"},
               "settlement":{"document_settlement","party_settlement","control_account_gap"},
               "payroll":{"payroll_reconciliation"}}
    if (not isinstance(observations,dict) or not isinstance(sources,dict)
            or not isinstance(expected_components,(tuple,list)) or not expected_components
            or any(not isinstance(k,str) or k not in operations for k in expected_components)
            or len(set(expected_components))!=len(expected_components)
            or any(k not in operations for k in (*observations,*sources))):
        raise ValueError("explicit distinct supported financial review components required")
    def integer(value):
        if type(value) is int and len(str(abs(value)))<=100:return value
        if isinstance(value,str) and re.fullmatch(r"-?(?:0|[1-9][0-9]{0,99})",value):return int(value)
        raise ValueError("exact recorded integer minor amount required")
    def receipt_for(value,operation):
        if (not isinstance(value,dict) or value.get("operation")!=operation
                or not isinstance(value.get("source_id"),str) or not 1<=len(value["source_id"])<=128
                or value["source_id"]!=value["source_id"].strip()
                or any(not isinstance(value.get(k),str) or not re.fullmatch(r"[a-f0-9]{64}",value[k]) for k in ("source_version","sha256"))):
            return None
        return {key:deepcopy(value[key]) for key in ("source_id","source_version","sha256","operation","query_scope","dependency_sources") if key in value}
    findings=[];coverage={}
    for label,operation in operations.items():
        expected=label in expected_components
        entry={"expected":expected,"state":"not_provided","gaps":[],"source_row_count":0,
               "finding_count":0,"assurance":"recorded_source_only_not_independently_verified"}
        coverage[label]=entry
        if label not in observations:
            entry["gaps"].append("component_not_provided")
            continue
        receipt=receipt_for(sources.get(label),operation)
        if receipt is None:
            entry.update(state="unavailable",gaps=["valid_versioned_source_receipt_not_provided"])
            continue
        entry["source"]=receipt
        query_scope=receipt.get("query_scope")
        if isinstance(query_scope,dict) and query_scope.get("scope_limited") is True:
            entry["gaps"].append("source_scope_limited")
        observation=observations[label]
        if (not isinstance(observation,dict) or not isinstance(observation.get("rows"),list)
                or not isinstance(observation.get("missing_fields"),list)
                or len(observation["rows"])>MAX_ROWS):
            entry.update(state="unavailable",gaps=["component_failed_or_observation_shape_invalid"])
            continue
        rows=observation["rows"]
        entry["source_row_count"]=len(rows)
        entry["missing_fields"]=deepcopy(observation["missing_fields"])
        if observation["missing_fields"]:entry["gaps"].append("source_observation_has_missing_fields")
        if not rows:
            entry.update(state="unavailable")
            entry["gaps"].append("no_recorded_rows_not_zero")
            continue
        projected=[]
        for index,row in enumerate(rows):
            if not isinstance(row,dict) or any(not isinstance(key,str) for key in row):
                entry["gaps"].append("invalid_evidence_row_"+str(index));continue
            if isinstance(row.get("status"),str) and row["status"].lower() in {"no_data","failed","error","blocked","not_run"}:
                entry["gaps"].append("unavailable_source_row_"+str(index));continue
            if row.get("details_truncated") is True:
                entry["gaps"].append("reconciliation_exception_details_truncated")
            try:
                if label=="reconciliation":
                    if not isinstance(row.get("kind"),str) or row["kind"] not in {"summary","amount_mismatch","timing","unmatched_bank","unmatched_other"}:
                        raise ValueError("unrecognized recorded reconciliation row")
                elif not isinstance(row.get("mode"),str) or row["mode"] not in row_modes[label]:
                    raise ValueError("unrecognized recorded component row mode")
                if "status" in row and not isinstance(row["status"],str):
                    raise ValueError("invalid recorded source status")
                if "omitted_party_count" in row and integer(row["omitted_party_count"])>0:
                    entry["gaps"].append("party_listing_has_omitted_rows")
                # All monetary fields used below must already be exact recorded
                # integers. Their signs alone do not establish contradictions.
                values={key:integer(value) for key,value in row.items() if key.endswith("_minor")}
                selected=[]
                def add(category,code,fields):selected.append((category,code,fields))
                mode,status=row.get("mode"),row.get("status")
                if label=="reconciliation":
                    if row.get("kind")=="summary":
                        gap=values["difference_minor"]
                        if (gap!=values["bank_total_minor"]-values["other_total_minor"]
                                or status not in {"exceptions","reconciled"}
                                or status=="reconciled" and (gap!=0 or integer(row.get("exception_count",0))!=0)):
                            raise ValueError("recorded reconciliation identity invalid")
                        if gap:
                            add("exact_discrepancy","RECORDED_RECONCILIATION_DIFFERENCE",["difference_minor","bank_total_minor","other_total_minor"])
                        elif integer(row.get("exception_count",0))>0:
                            add("risk_observation","RECONCILIATION_EXCEPTIONS_DESPITE_ZERO_NET_DIFFERENCE",["exception_count","exception_counts","difference_minor"])
                    elif row.get("kind")=="amount_mismatch" and values.get("effect_minor",0):
                        add("exact_discrepancy","RECORDED_MATCHED_PAIR_AMOUNT_DIFFERENCE",["effect_minor","bank_id","other_id","rule"])
                    elif row.get("kind") in {"timing","unmatched_bank","unmatched_other"}:
                        add("risk_observation","RECORDED_UNRESOLVED_RECONCILIATION_ITEM",["kind","effect_minor","bank_id","other_id","rule"])
                elif label=="ledger":
                    if mode=="trial_balance" or mode=="financial_statement" and row.get("statement")=="balance_sheet":
                        gap=values["amount_minor"]
                        measured=(values["debit_minor"]-values["credit_minor"] if mode=="trial_balance"
                                  else values["assets_minor"]-values["liabilities_minor"]-values["equity_minor"])
                        if measured!=gap or status not in {"balanced","unbalanced"} or (status=="balanced")!=(gap==0):
                            raise ValueError("recorded accounting control identity/status invalid")
                        if gap:add("exact_discrepancy","RECORDED_ACCOUNTING_CONTROL_NONZERO",["mode","statement","status","amount_minor"])
                    if (mode=="net_income" or mode=="financial_statement" and row.get("statement")=="profit_loss") and values["amount_minor"]<0:
                        add("risk_observation","RECORDED_NEGATIVE_PROFIT",["mode","statement","amount_minor","income_minor","expense_minor"])
                    if mode=="financial_comparison":
                        if values.get("current_profit_minor",0)<0:
                            add("risk_observation","RECORDED_NEGATIVE_CURRENT_PROFIT",["current_profit_minor","previous_profit_minor"])
                        if row.get("component")=="profit_change" and values["amount_minor"]<0:
                            add("risk_observation","RECORDED_PROFIT_DECLINE",["amount_minor","current_profit_minor","previous_profit_minor"])
                elif label=="settlement":
                    if mode=="control_account_gap":
                        gap=values["gap_minor"]
                        if (gap!=values["control_balance_minor"]-values["subledger_balance_minor"] or values["amount_minor"]!=gap
                                or status not in {"matched","mismatch"} or (status=="matched")!=(gap==0)):
                            raise ValueError("recorded subledger control identity/status invalid")
                        if gap:add("exact_discrepancy","RECORDED_CONTROL_SUBLEDGER_DIFFERENCE",["gap_minor","control_balance_minor","subledger_balance_minor","control_account"])
                    elif mode in {"document_settlement","party_settlement"}:
                        if values.get("due_minor",0)>0:
                            add("risk_observation","RECORDED_OPEN_SETTLEMENT_DUE",["due_minor","amount_minor","document_id","party_id"])
                        if values.get("credit_balance_minor",0)>0:
                            add("risk_observation","RECORDED_SEPARATE_CREDIT_BALANCE",["credit_balance_minor","credit_direction","document_id","party_id"])
                elif label=="payroll" and mode=="payroll_reconciliation":
                    gap=values["difference_minor"]
                    if (gap!=values["completed_run_total_minor"]-values["gl_expense_minor"] or values["amount_minor"]!=values["gl_expense_minor"]
                            or status not in {"matched","mismatch"} or (status=="matched")!=(gap==0)):
                        raise ValueError("recorded payroll comparison identity/status invalid")
                    if gap:add("exact_discrepancy","RECORDED_PAYROLL_RUN_GL_DIFFERENCE",["difference_minor","completed_run_total_minor","gl_expense_minor"])
                elif label in {"receivables","payables"}:
                    if mode=="document_days" and integer(row["calendar_days_past_due"])>0 and values["amount_minor"]>0:
                        add("risk_observation","RECORDED_OVERDUE_DOCUMENT",["amount_minor","calendar_days_past_due","document_id"])
                    elif mode=="due_date_ageing" and integer(row["minimum_days"])>0 and values["amount_minor"]>0:
                        add("risk_observation","RECORDED_OVERDUE_AMOUNT_IN_REQUESTED_BUCKET",["amount_minor","minimum_days","maximum_days","document_count"])
                    elif values.get("amount_minor",0)>0:
                        add("observation","RECORDED_OPEN_AMOUNT_NOT_AUTOMATICALLY_OVERDUE",["mode","amount_minor","open_total_minor"])
                if not selected:add("observation","RECORDED_SOURCE_OBSERVATION",["mode","kind","status","amount_minor"])
                for category,code,fields in selected:
                    projected.append({"component":label,"category":category,"code":code,"operation":operation,
                        "source":deepcopy(receipt),"row_index":index,"evidence":deepcopy(row),
                        "evidence_fields":[key for key in fields if key in row],
                        "assurance":"recorded_source_only_not_independently_verified",
                        "interpretation":"recorded_difference_no_inferred_cause_fraud_or_audit_opinion" if category=="exact_discrepancy" else "source_observation_not_accounting_contradiction_or_forecast"})
            except (ValueError,TypeError,KeyError):
                entry["gaps"].append("invalid_exact_evidence_or_control_identity_row_"+str(index))
        findings.extend(projected)
        entry["finding_count"]=len(projected)
        entry["gaps"]=list(dict.fromkeys(entry["gaps"]))
        entry["state"]="available_limited" if entry["gaps"] else "available_recorded_source_only"
        if not projected:entry["state"]="unavailable"
    missing=[label for label in expected_components if coverage[label]["state"]!="available_recorded_source_only"]
    counts=Counter(finding["category"] for finding in findings)
    return {"summary":{"status":"incomplete" if missing else "recorded_source_only",
        "expected_components":list(expected_components),"components_with_coverage_gaps":missing,
        "exact_discrepancy_count":counts["exact_discrepancy"],"risk_observation_count":counts["risk_observation"],
        "observation_count":counts["observation"],"finding_count":len(findings),
        "aggregation":"no_cross_component_or_cross_currency_sum;findings_may_overlap",
        "forecast":"NOT_PROVIDED","independent_verification":"NOT_ESTABLISHED_BY_THIS_PROJECTION",
        "financial_health":"NOT_ASSESSED","audit_opinion":"NOT_PROVIDED","effects":"NONE_READ_ONLY_DATA"},
        "findings":findings,"coverage":{"status":"incomplete" if missing else "complete",
            "scope":"expected_supplied_checks_only_not_whole_company_health_or_audit_assurance",
            "components":coverage}}


def shipment_date_gaps(orders,shipments,as_of,*,mode,threshold_days=None,confirmed_only=False):
    """R4 finflow.checks date-only controls over already owned mapped rows.

    Age starts at ordered_at. Shipment means a recorded shipped_at no later
    than as_of, never a delivered status or a confirmation date. The caller
    retains source ownership/completeness and output population disclosures.
    """
    modes={"not_shipped_after_days","shipped_late","shipment_status_no_date","status_mismatch"}
    if mode not in modes or type(confirmed_only) is not bool:
        raise ValueError("explicit shipment-date mode and boolean confirmed filter required")
    if (threshold_days is not None and (type(threshold_days) is not int or not 0<=threshold_days<=3652058)
            or mode=="not_shipped_after_days" and threshold_days is None
            or mode!="not_shipped_after_days" and confirmed_only
            or mode in {"shipment_status_no_date","status_mismatch"} and threshold_days is not None):
        raise ValueError("explicit age threshold required;status checks take no threshold or confirmed filter")
    def day(value):
        if not isinstance(value,str) or date.fromisoformat(value).isoformat()!=value:
            raise ValueError("canonical ISO source date required")
        return date.fromisoformat(value)
    def identifier(value):
        if not isinstance(value,str) or not value or value!=value.strip() or len(value)>128:
            raise ValueError("explicit canonical source identifier/status required")
        return value
    cutoff=day(as_of)
    if (not isinstance(orders,(list,tuple)) or not isinstance(shipments,(list,tuple))
            or not orders or len(orders)>MAX_ROWS or len(shipments)>MAX_ROWS):
        raise ValueError("bounded nonempty order source and bounded shipment source required")
    indexed={};dated=defaultdict(list);shipment_ids=defaultdict(list);seen=set()
    items=[]
    stages={"open","confirmed","shipped","invoiced"}
    transit_statuses={"in-transit","in transit","shipped","delivered","dispatched"}
    for row in orders:
        if not isinstance(row,dict) or not {"id","status","ordered_at","promised_at"}.issubset(row):
            raise ValueError("explicit order identifier/status/order-date/promise-date columns required")
        oid,status=identifier(row["id"]),identifier(row["status"])
        ordered=day(row["ordered_at"])
        promised=day(row["promised_at"]) if row["promised_at"] is not None else None
        if oid in indexed or promised is not None and promised<ordered:
            raise ValueError("unique orders with consistent promise/order chronology required")
        if mode in {"not_shipped_after_days","status_mismatch"} and status.lower() not in stages:
            raise ValueError("order age and status checks require known explicit stages;no guessed status role")
        if mode=="shipped_late" and promised is None:
            raise ValueError("ship-after-promise needs actual per-order promised date;absence is not on-time")
        indexed[oid]=(ordered,promised,status)
    for row in shipments:
        if not isinstance(row,dict) or not {"id","order_id","shipped_at","status"}.issubset(row):
            raise ValueError("explicit shipment identifier/order/ship-date/status columns required")
        sid,oid=identifier(row["id"]),identifier(row["order_id"])
        shipment_status=identifier(row["status"])
        if sid in seen or oid not in indexed:
            raise ValueError("unique shipments with resolved order source required")
        seen.add(sid);shipment_ids[oid].append(sid)
        shipped=day(row["shipped_at"]) if row["shipped_at"] is not None else None
        if shipped is not None:
            if shipped<indexed[oid][0]:raise ValueError("shipment predates actual order date")
            dated[oid].append((shipped,sid))
        elif mode=="shipment_status_no_date" and shipment_status.lower() in transit_statuses:
            items.append({"code":"SHIPMENT_STATUS_NO_DATE","shipment_id":sid,"order_id":oid,
                "shipment_status":shipment_status,
                "source_scope":"current_snapshot_status_with_missing_ship_date_not_historical_or_delivery_evidence"})
    if mode=="shipment_status_no_date":
        return sorted(items,key=lambda item:item["shipment_id"])
    for oid,(ordered,promised,status) in sorted(indexed.items()):
        if ordered>cutoff:continue
        if confirmed_only and status.lower() not in {"confirmed","shipped","invoiced"}:continue
        shipped=sorted((d,sid) for d,sid in dated[oid] if d<=cutoff)
        common={"order_id":oid,"ordered_at":ordered.isoformat(),"as_of":as_of,
                "calendar_basis":"calendar_days_not_business_days","order_status":status,
                "confirmed_filter_basis":"current_status_confirmed_or_later_not_confirmation_date" if confirmed_only else "not_requested",
                "source_scope":"dated_shipments_through_as_of_not_delivery_or_confirmation_history",
                "future_dated_shipment_count":sum(d>cutoff for d,_ in dated[oid])}
        if mode=="not_shipped_after_days":
            age=(cutoff-ordered).days
            if not shipped and age>threshold_days:
                items.append({**common,"code":"NOT_SHIPPED_AFTER_DAYS","age_days":age,
                    "threshold_days":threshold_days,"comparison":"strictly_greater_than_threshold",
                    "age_basis":"as_of_minus_ordered_at","shipment_ids":sorted(shipment_ids[oid])})
        elif mode=="status_mismatch":
            finding = {
                "code": "ORDER_SHIPMENT_STATUS_MISMATCH",
                "order_id": oid,
                "order_status": status,
                "as_of": cutoff.isoformat(),
                "source_scope": "current_order_status_vs_recorded_ship_dates_through_as_of",
            }
            if status.lower() in {"open", "confirmed"} and shipped:
                first, sid = shipped[0]
                items.append({**finding, "rule": "shipped_but_status_earlier",
                              "shipment_id": sid, "first_shipped_at": first.isoformat()})
            elif status.lower() in {"shipped", "invoiced"} and not shipped:
                items.append({**finding, "rule": "status_ahead_of_shipment",
                              "shipment_ids_in_snapshot": sorted(shipment_ids[oid])})
        elif shipped and shipped[0][0]>promised:
            first,sid=shipped[0];late=(first-promised).days
            if threshold_days is None or late>threshold_days:
                item={**common,"code":"SHIPPED_LATE","shipment_id":sid,"first_shipped_at":first.isoformat(),
                    "promised_at":promised.isoformat(),"days_late":late,
                    "lateness_basis":"first_recorded_ship_date_through_as_of_minus_promised_at"}
                if threshold_days is not None:
                    item.update(threshold_days=threshold_days,comparison="strictly_greater_than_threshold")
                items.append(item)
    return items


def customer_gross_profit(frame, query, *, readback=False):
    """Adapt R4 finbiz's exact period/line/cost/customer filters to owned snapshots."""

    scope = query.customer_profit
    customers = {row["id"] for row in frame["customer"]}
    invoices = {row["id"]: row for row in frame["invoice"]
                if scope.period_start <= row["issued_at"] <= query.as_of}
    costs = {row["id"]: row["cost"] for row in frame["product"]}
    posted_statuses = {"posted", "open", "unpaid", "partially_paid", "paid", "overdue"}
    if not invoices:
        raise ValueError("customer profit needs actual invoices in the stated period")

    # Convert validated bounded decimals directly. Readback traverses by
    # invoice with independent Decimal sums, without reusing Fraction totals.
    def number(value, kind):
        if value is None or isinstance(value, bool):
            raise ValueError("customer profit requires complete numeric source cells")
        decimal = Decimal(str(value))
        if not decimal.is_finite() or decimal < 0:
            raise ValueError("customer profit needs nonnegative posted figures;use settlement for credits")
        return kind(decimal)

    for invoice in invoices.values():
        status = invoice["status"]
        if (invoice["customer_id"] not in customers or invoice["currency"] != query.currency
                or not isinstance(status, str) or status.lower() not in posted_statuses):
            raise ValueError("customer profit needs posted invoices and confirmed customers and currency")
    period_lines = [row for row in frame["invoice_line"] if row["invoice_id"] in invoices]
    if any(row["product_id"] not in costs or costs[row["product_id"]] is None for row in period_lines):
        raise ValueError("customer profit requires confirmed product unit costs")

    def primary_totals():
        by_invoice = defaultdict(lambda: [Fraction(0), Fraction(0), 0])
        for line in period_lines:
            entry = by_invoice[line["invoice_id"]]
            entry[0] += number(line["line_total"], Fraction)
            entry[1] += number(line["qty"], Fraction) * number(costs[line["product_id"]], Fraction)
            entry[2] += 1
        by_customer = defaultdict(lambda: [Fraction(0), Fraction(0), 0])
        for invoice_id, invoice in invoices.items():
            revenue, cost, line_count = by_invoice[invoice_id]
            if not line_count or revenue != number(invoice["subtotal"], Fraction):
                raise ValueError("customer profit invoice lines disagree with the recorded net subtotal")
            customer = by_customer[invoice["customer_id"]]
            customer[0] += revenue
            customer[1] += cost
            customer[2] += 1
        return by_customer

    def readback_totals():
        lines_by_invoice = defaultdict(list)
        for line in reversed(period_lines):
            lines_by_invoice[line["invoice_id"]].append(line)
        parts = defaultdict(list)
        for invoice_id in sorted(invoices):
            invoice = invoices[invoice_id]
            lines = lines_by_invoice.get(invoice_id, ())
            subtotal = number(invoice["subtotal"], Decimal)
            if not lines or subtotal != sum((number(line["line_total"], Decimal) for line in lines), Decimal(0)):
                raise ValueError("customer profit invoice lines disagree with the recorded net subtotal")
            cost = sum((number(line["qty"], Decimal) * number(costs[line["product_id"]], Decimal)
                        for line in lines), Decimal(0))
            parts[invoice["customer_id"]].append((subtotal, cost))
        return {key: (sum((part[0] for part in group), Decimal(0)),
                      sum((part[1] for part in group), Decimal(0)), len(group))
                for key, group in parts.items()}

    # Existing snapshot guards bound input precision to 40 digits and scale
    # to 18. The product and every bounded batch sum remain exact at 160.
    with localcontext() as context:
        context.prec = 160
        totals = readback_totals() if readback else primary_totals()

    opportunities = {}
    if scope.upsell_basis:
        known = set(scope.open_stages) | set(scope.closed_stages)
        rows = frame["opportunity"]
        for opportunity in rows:
            if (opportunity["customer_id"] not in customers or opportunity["stage"] not in known
                    or opportunity.get("currency") != query.currency):
                raise ValueError("upsell needs confirmed stage, customer and currency on every opportunity")
        if readback:
            grouped = defaultdict(list)
            for opportunity in reversed(rows):
                if opportunity["stage"] in scope.open_stages:
                    grouped[opportunity["customer_id"]].append(number(opportunity["amount"], Decimal))
            with localcontext() as context:
                context.prec = 160
                opportunities = {
                    customer: (Fraction(sum(amounts, Decimal(0))), len(amounts))
                    for customer, amounts in grouped.items()
                }
        else:
            for opportunity in rows:
                if opportunity["stage"] in scope.open_stages:
                    customer = opportunity["customer_id"]
                    total, count = opportunities.get(customer, (Fraction(0), 0))
                    opportunities[customer] = (total + number(opportunity["amount"], Fraction), count + 1)

    items = []
    for customer_id, (revenue, cost, invoice_count) in totals.items():
        revenue, cost = Fraction(revenue), Fraction(cost)
        profit = revenue - cost
        if (scope.profit_filter == "profit" and profit <= 0
                or scope.profit_filter == "loss" and profit >= 0):
            continue
        if scope.revenue_below is not None and revenue >= Fraction(scope.revenue_below):
            continue
        if scope.upsell_basis and opportunities.get(customer_id, (0, 0))[0] <= 0:
            continue
        item = {
            "customer_id": customer_id,
            "invoice_count": invoice_count,
            "net_line_revenue_exact": str(revenue),
            "snapshot_product_cost_exact": str(cost),
            "gross_profit_exact": str(profit),
            "currency": query.currency,
        }
        if scope.upsell_basis:
            amount, count = opportunities[customer_id]
            item.update(current_open_opportunity_amount_exact=str(amount), current_open_opportunity_count=count)
        items.append(item)

    if scope.bottom_n is not None:
        items.sort(key=lambda item: (Fraction(item["net_line_revenue_exact"]), item["customer_id"]))
    else:
        items.sort(key=lambda item: (-Fraction(item["gross_profit_exact"]), item["customer_id"]))
    matched = len(items)
    if scope.bottom_n is not None:
        items = items[:scope.bottom_n]
    return items, {
        "period_start": scope.period_start,
        "period_end_inclusive": query.as_of,
        "cost_basis": scope.cost_basis,
        "profit_basis": "net_invoice_lines_confirmed_against_each_subtotal_less_quantity_times_snapshot_unit_cost",
        "cost_limit": "no_historical_cost_or_overhead_allocation",
        "population": "customers_with_at_least_one_posted_invoice_in_period",
        "profit_filter": scope.profit_filter,
        "revenue_below_exact": str(Fraction(scope.revenue_below)) if scope.revenue_below is not None else "not_requested",
        "bottom_n": scope.bottom_n if scope.bottom_n is not None else "not_requested",
        "matched_before_bottom_limit": matched,
        "order": "revenue_ascending_then_customer_id" if scope.bottom_n is not None else "gross_profit_descending_then_customer_id",
        "upsell_basis": scope.upsell_basis or "not_requested",
        "opportunity_limit": "current_stage_snapshot_not_historical_or_predicted" if scope.upsell_basis else "not_requested",
    }


def compare_order_lines(order_lines,document_lines,receipts):
    """R4 finrecon.compare_lines, as exact data behind the existing file route.

    Tuples are explicit (order,product,qty,price), (document,order,product,qty,
    price), (order,product,qty). No implicit document joins, SQL or new runner.
    Exceptions overlap and must never be summed as an explained ledger delta.
    """
    keyed={}
    def slot(order,product):
        return keyed.setdefault((order,product),{"ordered":Fraction(),"order_prices":set(),"received":Fraction(),
            "invoiced":Fraction(),"amount":Fraction(),"document_prices":set(),"documents":set(),"decimal_amount":Decimal(0)})
    def exact(value):
        number=Decimal(str(value))
        if not number.is_finite() or number<0:raise ValueError("explicit nonnegative three-way measures required")
        return Fraction(number)
    for order,product,quantity,price in order_lines:
        row=slot(order,product);row["ordered"]+=exact(quantity);row["order_prices"].add(exact(price))
    for order,product,quantity in receipts:slot(order,product)["received"]+=exact(quantity)
    with localcontext() as context:
        context.prec=80
        for document,order,product,quantity,price in document_lines:
            row=slot(order,product);q,p=exact(quantity),exact(price)
            row["invoiced"]+=q;row["amount"]+=q*p;row["document_prices"].add(p);row["documents"].add(document)
            row["decimal_amount"]+=Decimal(str(quantity))*Decimal(str(price))
    scope={order for _,order,_,_,_ in document_lines}|{order for order,_,_ in receipts}
    items=[]
    for (order,product),row in sorted(keyed.items()):
        if order not in scope:continue
        if Fraction(row["decimal_amount"])!=row["amount"]:raise ValueError("three-way Decimal/Fraction amount cross-check failed")
        if len(row["order_prices"])>1:raise ValueError("multiple order prices require explicit line-level matching")
        expected=next(iter(row["order_prices"]),None)
        base={"order_id":order,"product_id":product,"document_ids":sorted(row["documents"]),
              "ordered_quantity":str(row["ordered"]),"received_quantity":str(row["received"]),
              "invoiced_quantity":str(row["invoiced"]),"numeric_basis":"exact_rational_strings_Decimal_amount_crosscheck"}
        def append(code,quantity,amount):items.append(dict(base,code=code,quantity_difference=str(quantity),amount_difference=str(amount)))
        if expected is None:
            append("PRODUCT_NOT_ON_ORDER",row["invoiced"],row["amount"])
            continue
        average=row["amount"]/row["invoiced"] if row["invoiced"] else Fraction()
        if row["invoiced"]>row["received"]:
            gap=row["invoiced"]-row["received"];append("INVOICED_NOT_RECEIVED",gap,gap*average)
        elif row["received"]>row["invoiced"]:
            gap=row["received"]-row["invoiced"];append("RECEIVED_NOT_INVOICED",gap,gap*expected)
        if row["invoiced"] and (len(row["document_prices"])!=1 or average!=expected):
            append("PRICE_MISMATCH",Fraction(),row["amount"]-row["invoiced"]*expected)
        if max(row["invoiced"],row["received"])>row["ordered"]:
            append("OVER_ORDER_QUANTITY",max(row["invoiced"],row["received"])-row["ordered"],Fraction())
    return items


class FinancialMapping(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    record_id: str = Field(min_length=1, max_length=100)
    date: str = Field(min_length=1, max_length=100)
    amount: str = Field(min_length=1, max_length=100)
    currency: str = Field(min_length=1, max_length=100)
    reference: str = Field(min_length=1, max_length=100)
    account: str = Field(min_length=1, max_length=100)
    account_value: str = Field(min_length=1, max_length=100)
    reference_prefix: str = Field(default="", max_length=100)
    amount_format: Literal["minor", "major"] = "minor"
    delimiter: Literal[",", ";", "\t", "|"] = ","
    data_format: Literal["delimited", "json", "xls", "xlsx", "sqlite", "sql"] = "delimited"
    sheet: str | None = Field(default=None, max_length=100)


class ReconciliationQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    operation: Literal["finance.reconcile"]
    peer_file_id: str = Field(min_length=1, max_length=64)
    peer_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    mapping: FinancialMapping
    peer_mapping: FinancialMapping
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    period_start: str
    period_end: str
    minor_units: int = Field(default=2, ge=0, le=6, strict=True)
    window_days: int = Field(default=0, ge=0, le=7, strict=True)
    max_details: int = Field(default=25, ge=1, le=50, strict=True)

    @model_validator(mode="after")
    def period(self):
        for value in (self.period_start, self.period_end):
            if date.fromisoformat(value).isoformat() != value:
                raise ValueError("ISO calendar date required")
        if self.period_start > self.period_end:
            raise ValueError("reversed reconciliation period")
        return self


def records(raw, mapping, query, *, readback=False):
    reader = _table_rows(raw, mapping.delimiter, mapping.data_format, mapping.sheet)
    names = next(reader, [])
    required = {getattr(mapping, key) for key in ("record_id", "date", "amount", "currency", "reference", "account")}
    if not required.issubset(names) or len(names) != len(set(names)) or len(names) > MAX_COLUMNS:
        raise ValueError("unknown or ambiguous financial columns")
    result, seen = [], set()
    lo, hi = date.fromisoformat(query.period_start).toordinal(), date.fromisoformat(query.period_end).toordinal()
    for index, cells in enumerate(reader, 1):
        if index > MAX_ROWS or len(cells) != len(names):
            raise ValueError("financial table exceeds bounds")
        row = dict(zip(names, cells, strict=True))
        if row[mapping.currency] != query.currency or row[mapping.account] != mapping.account_value:
            continue
        rid, day, value = row[mapping.record_id], row[mapping.date], row[mapping.amount].translate(_DIGITS)
        if not rid or len(rid) > 128 or rid in seen:
            raise ValueError("financial record IDs must be unique")
        seen.add(rid)
        parsed_day = date.fromisoformat(day)
        if parsed_day.isoformat() != day or not re.fullmatch(r"[+-]?[0-9]{1,16}(?:\.[0-9]{1,6})?", value):
            raise ValueError("invalid financial amount/date")
        scale = 10 ** query.minor_units if mapping.amount_format == "major" else 1
        amount = Decimal(value) * scale if readback else Fraction(value) * scale
        if amount != int(amount):
            raise ValueError("fractional minor units require explicit rounding policy")
        ref = row[mapping.reference].strip()
        if mapping.reference_prefix and ref.startswith(mapping.reference_prefix):
            ref = ref[len(mapping.reference_prefix):]
        if len(ref) > 256:
            raise ValueError("financial reference exceeds bounds")
        ordinal = parsed_day.toordinal()
        if lo - query.window_days <= ordinal <= hi + query.window_days:
            result.append({"id": rid, "day": ordinal, "amount": str(int(amount)), "ref": ref.strip().casefold()})
    return result


def match_records(left, right, window, *, readback=False):
    """Independent indexed-Python vs read-only-SQL candidate enumeration."""
    pairs, used_left, used_right = [], set(), set()
    connection = sqlite3.connect(":memory:") if readback else None
    try:
        if connection:
            ticks = [0]
            def budget():
                ticks[0] += 1
                return ticks[0] > 20000
            connection.set_progress_handler(budget, 1000)
            for table, rows in (("bank", left), ("other", right)):
                connection.execute(f"CREATE TABLE {table} (id TEXT PRIMARY KEY, day INTEGER, amount TEXT, ref TEXT)")
                connection.executemany(f"INSERT INTO {table} VALUES (?,?,?,?)",
                                       [(r["id"], r["day"], r["amount"], r["ref"]) for r in rows])
                connection.execute(f"CREATE INDEX {table}_ref ON {table}(ref)")
                connection.execute(f"CREATE INDEX {table}_amount ON {table}(amount,day)")
            connection.execute("PRAGMA query_only=ON")
        for rule, gap in (("reference", window), ("same_day", 0), ("window", window)):
            remaining_left = [r for r in left if r["id"] not in used_left]
            remaining_right = [r for r in right if r["id"] not in used_right]
            edges = []
            inspected = 0
            if connection:
                condition = ("b.ref != '' AND b.ref=o.ref" if rule == "reference" else
                             "b.amount=o.amount AND (b.ref='' OR o.ref='' OR b.ref=o.ref)")
                # Only constant table/condition strings; all external values stay bound.
                cursor = connection.execute(
                    "SELECT b.id,o.id FROM bank b JOIN other o ON " + condition +
                    " AND o.day BETWEEN b.day-? AND b.day+? LIMIT 200001", (gap, gap),
                )
                for a, b in cursor:
                    inspected += 1
                    if inspected > 200000:
                        raise ValueError("reconciliation candidate limit exceeded")
                    if a not in used_left and b not in used_right:
                        edges.append((a, b))
                if len(edges) > 200000:
                    raise ValueError("reconciliation candidate limit exceeded")
            else:
                buckets = defaultdict(list)
                for row in remaining_right:
                    key = row["ref"] if rule == "reference" else row["amount"]
                    buckets[key].append(row)
                for row in remaining_left:
                    key = row["ref"] if rule == "reference" else row["amount"]
                    if rule == "reference" and not key:
                        continue
                    for other in buckets[key]:
                        inspected += 1
                        if inspected > 200000:
                            raise ValueError("reconciliation candidate limit exceeded")
                        if abs(row["day"] - other["day"]) <= gap and (
                            rule == "reference" or not row["ref"] or not other["ref"] or row["ref"] == other["ref"]
                        ):
                            edges.append((row["id"], other["id"]))
            left_counts, right_counts = Counter(a for a, _ in edges), Counter(b for _, b in edges)
            chosen = sorted((a, b) for a, b in edges if left_counts[a] == right_counts[b] == 1)
            for a, b in chosen:
                used_left.add(a); used_right.add(b); pairs.append((a, b, rule))
        return pairs
    except sqlite3.OperationalError as exc:
        raise ValueError("reconciliation readback refused or exceeded work budget") from exc
    finally:
        if connection:
            connection.close()


def reconcile(raw, peer_raw, query, *, readback=False):
    left = records(raw, query.mapping, query, readback=readback)
    right = records(peer_raw, query.peer_mapping, query, readback=readback)
    pairs = match_records(left, right, query.window_days, readback=readback)
    left_by_id, right_by_id = {r["id"]: r for r in left}, {r["id"]: r for r in right}
    lo, hi = date.fromisoformat(query.period_start).toordinal(), date.fromisoformat(query.period_end).toordinal()
    number = Decimal if readback else int
    def in_period(row):
        return lo <= row["day"] <= hi
    def amount(row):
        return number(row["amount"]) if in_period(row) else number(0)
    left_total = sum((amount(r) for r in left), number(0))
    right_total = sum((amount(r) for r in right), number(0))
    details, matched_left, matched_right, exact = [], set(), set(), 0
    for a, b, rule in pairs:
        bank, other = left_by_id[a], right_by_id[b]
        matched_left.add(a); matched_right.add(b)
        if not in_period(bank) and not in_period(other):
            continue
        effect = amount(bank) - amount(other)
        if effect:
            details.append({"kind": "amount_mismatch" if in_period(bank) and in_period(other) else "timing",
                            "bank_id": a, "other_id": b, "effect_minor": str(int(effect)), "rule": rule})
        else:
            exact += 1
    for side, rows, used, sign in (("bank", left, matched_left, 1), ("other", right, matched_right, -1)):
        for row in rows:
            if row["id"] not in used and in_period(row):
                details.append({"kind": "unmatched_" + side, "bank_id": row["id"] if side == "bank" else "",
                                "other_id": row["id"] if side == "other" else "",
                                "effect_minor": str(int(amount(row) * sign)), "rule": "no_unique_compatible_match"})
    details.sort(key=lambda r: (r["kind"], r["bank_id"], r["other_id"]))
    difference = left_total - right_total
    if sum((number(r["effect_minor"]) for r in details), number(0)) != difference:
        raise ArithmeticError("reconciliation explanations do not sum to difference")
    summary = {"kind": "summary", "currency": query.currency, "minor_units": query.minor_units,
               "period_start": query.period_start, "period_end": query.period_end,
               "bank_total_minor": str(int(left_total)), "other_total_minor": str(int(right_total)),
               "difference_minor": str(int(difference)), "exact_pairs": exact,
               "exception_count": len(details), "exception_counts": dict(sorted(Counter(r["kind"] for r in details).items())),
               "status": "no_data" if not any(in_period(r) for r in left + right) else "exceptions" if details else "reconciled",
               "fraud_assessment": "NOT_ASSESSED", "prediction": "NOT_RUN",
               "details_truncated": len(details) > query.max_details,
               "details_sha256": sha256(json.dumps(details, sort_keys=True).encode()).hexdigest(),
               "pairs_sha256": sha256(json.dumps(sorted(pairs)).encode()).hexdigest()}
    return {"rows": [summary, *details[:query.max_details]], "missing_fields": []}


class LedgerMapping(BaseModel):
    """Explicit uploaded journal-line columns; no guessed account taxonomy."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    record_id: str = Field(min_length=1, max_length=100)
    date: str = Field(min_length=1, max_length=100)
    account: str = Field(min_length=1, max_length=100)
    debit: str = Field(min_length=1, max_length=100)
    credit: str = Field(min_length=1, max_length=100)
    currency: str = Field(min_length=1, max_length=100)
    category: str | None = Field(default=None, min_length=1, max_length=100)

    @model_validator(mode="after")
    def distinct_columns(self):
        names = [name for name in self.model_dump().values() if name is not None]
        if len(names) != len(set(names)):
            raise ValueError("ledger roles require distinct columns")
        return self


class StatementControlPin(BaseModel):
    """Existing owned control-analysis source and complete query version."""
    model_config = ConfigDict(extra="forbid",frozen=True)
    file_id: str = Field(min_length=1,max_length=64)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    version: str = Field(pattern=r"^[a-f0-9]{64}$")


class LedgerQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    operation: Literal["finance.ledger"]
    mode: Literal["trial_balance", "account_balance", "net_income", "account_movement", "income_total", "expense_total", "expense_account_total", "financial_statements", "financial_comparison"]
    mapping: LedgerMapping
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    as_of: str = Field(min_length=10, max_length=10)
    period_start: str | None = Field(default=None, min_length=10, max_length=10)
    account_value: str | None = Field(default=None, min_length=1, max_length=128)
    income_category: str | None = Field(default=None, min_length=1, max_length=128)
    expense_category: str | None = Field(default=None, min_length=1, max_length=128)
    comparison_start: str | None = Field(default=None,min_length=10,max_length=10)
    comparison_end: str | None = Field(default=None,min_length=10,max_length=10)
    comparison_view: Literal["both","change","growth"] | None = None
    asset_category: str | None = Field(default=None,min_length=1,max_length=128)
    liability_category: str | None = Field(default=None,min_length=1,max_length=128)
    equity_category: str | None = Field(default=None,min_length=1,max_length=128)
    statement_policy: Literal["equity_accounts_plus_undistributed_earnings_no_closing_entries"] | None = None
    statement_controls: dict[Literal["receivables","payables"],StatementControlPin] | None = None
    coverage_complete: bool = Field(default=False, strict=True)
    minor_units: int = Field(default=2, ge=0, le=6, strict=True)
    amount_format: Literal["minor", "major"] = "major"
    delimiter: Literal[",", ";", "\t", "|"] = ","
    data_format: Literal["delimited", "json", "xls", "xlsx", "sqlite", "sql"] = "delimited"
    sheet: str | None = Field(default=None, max_length=100)

    @model_validator(mode="after")
    def explicit_scope(self):
        for value in (self.as_of, self.period_start, self.comparison_start, self.comparison_end):
            if value is not None and date.fromisoformat(value).isoformat() != value:
                raise ValueError("explicit ISO date required")
        if not self.coverage_complete:
            raise ValueError("owner must declare complete ledger snapshot coverage")
        account_mode = self.mode in {"account_balance", "account_movement", "expense_account_total"}
        if account_mode != (self.account_value is not None):
            raise ValueError("account query needs exactly one explicit account")
        period_mode = self.mode in {"net_income", "account_movement", "income_total", "expense_total", "expense_account_total", "financial_statements", "financial_comparison"}
        if period_mode:
            if not self.period_start or self.period_start > self.as_of:
                raise ValueError("an explicit inclusive period is required")
        elif self.period_start is not None:
            raise ValueError("unused ledger period is not accepted")
        income_mode = self.mode in {"net_income", "income_total", "financial_statements", "financial_comparison"}
        expense_mode = self.mode in {"net_income", "expense_total", "expense_account_total", "financial_statements", "financial_comparison"}
        if (income_mode != (self.income_category is not None)
                or expense_mode != (self.expense_category is not None)):
            raise ValueError("exactly the requested category roles must be confirmed")
        if (income_mode or expense_mode) and not self.mapping.category:
            raise ValueError("a confirmed category column is required")
        if income_mode and expense_mode and self.income_category == self.expense_category:
            raise ValueError("income and expense categories must be distinct")
        extra_roles=(self.asset_category,self.liability_category,self.equity_category)
        if self.mode in {"financial_statements","financial_comparison"}:
            roles=(*extra_roles,self.income_category,self.expense_category)
            if (any(v is None or v!=v.strip() for v in roles) or len(set(roles))!=5
                    or self.statement_policy is None or self.statement_controls is None
                    or set(self.statement_controls)!={"receivables","payables"}
                    or len({p.file_id for p in self.statement_controls.values()})!=2):
                raise ValueError("five distinct confirmed roles,explicit earnings policy and two distinct pinned AR/AP controls required")
        elif any(v is not None for v in (*extra_roles,self.statement_policy,self.statement_controls)):
            raise ValueError("unused financial statement roles/policy/controls cannot be dropped")
        if self.mode=="financial_comparison":
            import calendar
            if self.comparison_start is None or self.comparison_end is None or self.comparison_view is None:
                raise ValueError("two explicit completed months and comparison output required")
            start,end,prior,prior_end=(date.fromisoformat(v) for v in (self.period_start,self.as_of,self.comparison_start,self.comparison_end))
            if (start.day!=1 or prior.day!=1 or end.year!=start.year or end.month!=start.month
                    or prior_end.year!=prior.year or prior_end.month!=prior.month or prior_end>=start
                    or end.day!=calendar.monthrange(end.year,end.month)[1] or prior_end.day!=calendar.monthrange(prior.year,prior.month)[1]):
                raise ValueError("comparison requires explicit disjoint complete calendar months,latest month first")
        elif any(v is not None for v in (self.comparison_start,self.comparison_end,self.comparison_view)):
            raise ValueError("unused financial comparison constraints cannot be ignored")
        return self


def _ledger_rows(raw, query, *, readback):
    reader = _table_rows(raw, query.delimiter, query.data_format, query.sheet)
    names = next(reader, [])
    required = {name for name in query.mapping.model_dump().values() if name is not None}
    if not required.issubset(names) or len(names) != len(set(names)) or len(names) > MAX_COLUMNS:
        raise ValueError("unknown or ambiguous ledger columns")
    result, seen = [], set()
    for index, cells in enumerate(reader, 1):
        if index > MAX_ROWS or len(cells) != len(names):
            raise ValueError("ledger table exceeds bounds")
        row = dict(zip(names, cells, strict=True))
        if row[query.mapping.currency] != query.currency:
            continue
        rid, day, account = (row[getattr(query.mapping, field)] for field in ("record_id", "date", "account"))
        if not rid or len(rid) > 128 or rid in seen or not account or len(account) > 128:
            raise ValueError("ledger line IDs/accounts must be explicit and unique")
        seen.add(rid)
        if date.fromisoformat(day).isoformat() != day:
            raise ValueError("ledger date must be ISO")
        values = []
        for key in ("debit", "credit"):
            text = row[getattr(query.mapping, key)].translate(_DIGITS)
            if not re.fullmatch(r"[0-9]{1,16}(?:\.[0-9]{1,6})?", text):
                raise ValueError("nonnegative ledger debit/credit required")
            number = Decimal(text) if readback else Fraction(text)
            amount = number * (10**query.minor_units if query.amount_format == "major" else 1)
            if amount != int(amount):
                raise ValueError("ledger fractional minor units need explicit source rounding")
            values.append(int(amount))
        if all(values):
            raise ValueError("a ledger line cannot contain both debit and credit")
        category = row[query.mapping.category] if query.mapping.category else ""
        if len(category) > 128:
            raise ValueError("ledger category exceeds limit")
        result.append((rid, day, account, category, *values))
    return result


def analyze_ledger(raw, query, *, readback=False, control_observations=None):
    """R4 finerp trial difference/account balance/net income on owned snapshots.

    Python integer/Fraction selection vs separately queried Decimal SQLite sums.
    Reproducibility does not establish external completeness or authentic books.
    """
    from decimal import localcontext
    with localcontext() as context:
        context.prec = 80
        if (query.mode in {"financial_statements","financial_comparison"}) != (control_observations is not None):
            raise ValueError("financial statements require real control observations,not a capability flag")
        records = _ledger_rows(raw, query, readback=readback)
        if query.mode in {"financial_statements","financial_comparison"}:
            return _compose_financial_statements(records,query,readback=readback,controls=control_observations)
        if readback:
            class ExactSum:
                def __init__(self):
                    self.total = Decimal(0)
                def step(self, value):
                    self.total += Decimal(value)
                def finalize(self):
                    return str(self.total)
            with sqlite3.connect(":memory:") as db:
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("CREATE TABLE ledger (id TEXT PRIMARY KEY, day TEXT, account TEXT, category TEXT, debit TEXT, credit TEXT)")
                db.executemany("INSERT INTO ledger VALUES (?,?,?,?,?,?)",
                               [(rid, day, account, category, str(debit), str(credit))
                                for rid, day, account, category, debit, credit in records])
                db.create_aggregate("exact_sum", 1, ExactSum)
                db.execute("PRAGMA query_only=ON")
                params = [query.as_of, query.period_start, query.period_start, query.account_value, query.account_value]
                # All SQL is fixed; owner values never become identifiers.
                selected = db.execute("SELECT id,account,category,debit,credit FROM ledger WHERE day <= ? AND (? IS NULL OR day >= ?) AND (? IS NULL OR account = ?)", params).fetchall()
                debit, credit = db.execute("SELECT exact_sum(debit),exact_sum(credit) FROM ledger WHERE day <= ? AND (? IS NULL OR day >= ?) AND (? IS NULL OR account = ?)", params).fetchone()
                debits, credits = int(debit or 0), int(credit or 0)
                if query.mode in {"net_income", "income_total"}:
                    income = db.execute("SELECT exact_sum(credit),exact_sum(debit),COUNT(*) FROM ledger WHERE day <= ? AND (? IS NULL OR day >= ?) AND (? IS NULL OR account = ?) AND category = ?", [*params, query.income_category]).fetchone()
                    inc, inc_count = int(income[0] or 0)-int(income[1] or 0), income[2]
                if query.mode in {"net_income", "expense_total", "expense_account_total"}:
                    expense = db.execute("SELECT exact_sum(debit),exact_sum(credit),COUNT(*) FROM ledger WHERE day <= ? AND (? IS NULL OR day >= ?) AND (? IS NULL OR account = ?) AND category = ?", [*params, query.expense_category]).fetchone()
                    exp, exp_count = int(expense[0] or 0)-int(expense[1] or 0), expense[2]
        else:
            selected = [(rid, account, category, debit, credit) for rid, day, account, category, debit, credit in records
                        if day <= query.as_of and (not query.period_start or day >= query.period_start)
                        and (query.account_value is None or account == query.account_value)]
            debits, credits = sum((r[3] for r in selected), 0), sum((r[4] for r in selected), 0)
            if query.mode in {"net_income", "income_total"}:
                income = [r for r in selected if r[2] == query.income_category]
                inc = sum((Fraction(r[4])-Fraction(r[3]) for r in income), Fraction())
                inc_count = len(income)
            if query.mode in {"net_income", "expense_total", "expense_account_total"}:
                expense = [r for r in selected if r[2] == query.expense_category]
                exp = sum((Fraction(r[3])-Fraction(r[4]) for r in expense), Fraction())
                exp_count = len(expense)
        if not selected:
            raise ValueError("no ledger data in declared scope; zero is not inferred")
        row = {"mode": query.mode, "currency": query.currency, "as_of": query.as_of,
               "minor_units": query.minor_units, "row_count": len(selected),
               "coverage": "owner_declared_snapshot_not_external_assurance"}
        if query.mode == "net_income":
            if not inc_count or not exp_count:
                raise ValueError("both mapped income/expense categories need source rows")
            row.update(amount_minor=str(int(inc-exp)), income_minor=str(int(inc)), expense_minor=str(int(exp)),
                       period_start=query.period_start, income_rows=inc_count, expense_rows=exp_count,
                       basis="income_credit_minus_debit_less_expense_debit_minus_credit", status="computed")
        elif query.mode in {"income_total", "expense_total", "expense_account_total"}:
            is_income = query.mode == "income_total"
            count, amount = (inc_count, inc) if is_income else (exp_count, exp)
            if not count:
                raise ValueError("requested category has no source rows in the declared period")
            row.update(amount_minor=str(int(amount)), period_start=query.period_start,
                       category=query.income_category if is_income else query.expense_category,
                       category_rows=count, basis="credit_minus_debit" if is_income else "debit_minus_credit",
                       status="computed")
            if query.mode=="expense_account_total":row["account"]=query.account_value
        else:
            row.update(amount_minor=str(debits-credits), debit_minor=str(debits), credit_minor=str(credits),
                       basis="debit_minus_credit", status="balanced" if debits == credits else "unbalanced")
            if query.mode in {"account_balance", "account_movement"}:
                row.update(account=query.account_value, status="computed")
                if query.mode == "account_movement":
                    row.update(period_start=query.period_start)
        return {"rows": [row], "missing_fields": []}


def _compose_financial_statements(records,query,*,readback,controls):
    """Five donor statement components; no authority or executable planning here."""
    if not isinstance(controls,dict) or set(controls)!={"receivables","payables"}:
        raise ValueError("both real source controls required")
    for side,observation in controls.items():
        rows=observation.get("rows",[]) if isinstance(observation,dict) else []
        if len(rows)!=1:raise ValueError("one complete control comparison required")
        row=rows[0]
        if (row.get("mode")!="control_account_gap" or row.get("side")!=side or row.get("as_of")!=query.as_of
                or row.get("currency")!=query.currency or row.get("minor_units")!=query.minor_units
                or row.get("status")!="matched" or row.get("gap_minor")!="0" or row.get("amount_minor")!="0"):
            raise ValueError("unreconciled or differently scoped control prohibits statement publication")
    roles={"asset":query.asset_category,"liability":query.liability_category,"equity":query.equity_category,
           "income":query.income_category,"expense":query.expense_category}
    selected=[r for r in records if r[1]<=query.as_of]
    accounts={}
    for _,_,account,category,_,_ in selected:
        if category not in roles.values() or account in accounts and accounts[account]!=category:
            raise ValueError("unclassified or contradictory account taxonomy prohibits complete statements")
        accounts[account]=category
    if not selected:raise ValueError("no statement journal;zero not inferred")
    for side,observation in controls.items():
        account=observation["rows"][0].get("control_account")
        if accounts.get(account)!=roles["asset" if side=="receivables" else "liability"]:
            raise ValueError("control account must belong to its confirmed asset/liability statement role")
    if readback:
        class ExactSum:
            def __init__(self):self.total=Decimal(0)
            def step(self,value):self.total+=Decimal(value)
            def finalize(self):return str(self.total)
        with sqlite3.connect(":memory:") as db:
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("CREATE TABLE statements (id TEXT PRIMARY KEY,day TEXT,category TEXT,debit TEXT,credit TEXT)")
            db.executemany("INSERT INTO statements VALUES (?,?,?,?,?)",[(r[0],r[1],r[3],str(r[4]),str(r[5])) for r in records])
            db.create_aggregate("exact_sum",1,ExactSum)
            db.execute("PRAGMA query_only=ON")
            cumulative=db.execute("SELECT category,exact_sum(debit),exact_sum(credit),COUNT(*) FROM statements WHERE day<=? GROUP BY category",(query.as_of,)).fetchall()
            period=db.execute("SELECT category,exact_sum(debit),exact_sum(credit),COUNT(*) FROM statements WHERE day BETWEEN ? AND ? GROUP BY category",(query.period_start,query.as_of)).fetchall()
            prior=(db.execute("SELECT category,exact_sum(debit),exact_sum(credit),COUNT(*) FROM statements WHERE day BETWEEN ? AND ? GROUP BY category",(query.comparison_start,query.comparison_end)).fetchall() if query.mode=="financial_comparison" else [])
        prior_totals={c:(Decimal(d),Decimal(cr),n) for c,d,cr,n in prior}
        totals={c:(Decimal(d),Decimal(cr),n) for c,d,cr,n in cumulative}
        period_totals={c:(Decimal(d),Decimal(cr),n) for c,d,cr,n in period}
    else:
        totals={};period_totals={};prior_totals={}
        for _,day,_,category,debit,credit in selected:
            groups=[totals,period_totals] if day>=query.period_start else [totals]
            if query.mode=="financial_comparison" and query.comparison_start<=day<=query.comparison_end:groups.append(prior_totals)
            for group in groups:
                d,c,n=group.get(category,(Fraction(0),Fraction(0),0));group[category]=(d+debit,c+credit,n+1)
    if any(c not in totals for c in roles.values()) or any(roles[r] not in period_totals for r in ("income","expense")):
        raise ValueError("all five cumulative roles and both period P&L roles need actual source rows")
    def balance(role,group):
        d,c,_=group[roles[role]]
        return d-c if role in {"asset","expense"} else c-d
    income,expense=(balance(r,period_totals) for r in ("income","expense"))
    assets,liabilities,equity_accounts=(balance(r,totals) for r in ("asset","liability","equity"))
    earnings=balance("income",totals)-balance("expense",totals)
    equity=equity_accounts+earnings;gap=assets-liabilities-equity
    common={"mode":"financial_statement","currency":query.currency,"as_of":query.as_of,"minor_units":query.minor_units,
            "row_count":len(selected),"statement_policy":query.statement_policy,"control_gate":"two_control_comparisons_zero_gap",
            "source_scope":"owner_confirmed_categories_and_no_closing_entries_not_statutory_statement_assurance"}
    for side,pin in query.statement_controls.items():
        common[side+"_control_source_id"]="upload-"+pin.file_id;common[side+"_control_source_version"]=pin.version
    if query.mode=="financial_comparison":
        if any(roles[r] not in prior_totals for r in ("income","expense")):
            raise ValueError("prior income and expense need source rows;no invented growth baseline")
        previous=balance("income",prior_totals)-balance("expense",prior_totals)
        current=income-expense;change=current-previous
        common.update(mode="financial_comparison",period_start=query.period_start,comparison_start=query.comparison_start,comparison_end=query.comparison_end,
                      current_profit_minor=str(int(current)),previous_profit_minor=str(int(previous)))
        output=[]
        if query.comparison_view in {"both","change"}:
            output.append({**common,"component":"profit_change","amount_minor":str(int(change)),"basis":"later_month_profit_minus_earlier_month_profit","status":"computed"})
        if query.comparison_view in {"both","growth"}:
            if previous<=0:raise ValueError("profit growth requires strictly positive prior profit;no infinite or misleading percentage")
            from decimal import ROUND_HALF_UP
            ratio=Fraction(change*100)/Fraction(previous)
            shown=(Decimal(ratio.numerator)/Decimal(ratio.denominator)).quantize(Decimal("0.000000000001"),rounding=ROUND_HALF_UP)
            if abs(Fraction(shown)-ratio)>Fraction(1,2*10**12):raise ArithmeticError("growth display precision violated")
            output.append({**common,"component":"profit_growth","percent_exact":str(ratio),"percent_approximation":format(shown,"f"),
                           "approximation_decimal_places":12,"display_rounding":"half_up_only_not_source_rounding","basis":"profit_change_divided_by_positive_prior_profit_times100","status":"computed"})
        return {"rows":output,"missing_fields":[]}
    def line(name,amount,basis,**fields):
        return {**common,"statement":name,"amount_minor":str(int(amount)),"basis":basis,"status":"computed",**fields}
    rows=[line("profit_loss",income-expense,"period_income_less_expense",period_start=query.period_start,income_minor=str(int(income)),expense_minor=str(int(expense))),
          line("assets",assets,"asset_debit_minus_credit_through_as_of"),
          line("liabilities",liabilities,"liability_credit_minus_debit_through_as_of"),
          line("equity",equity,"equity_accounts_plus_cumulative_earnings_no_closing_entries",equity_accounts_minor=str(int(equity_accounts)),earnings_minor=str(int(earnings))),
          line("balance_sheet",gap,"assets_minus_liabilities_minus_equity_including_earnings",assets_minor=str(int(assets)),liabilities_minor=str(int(liabilities)),equity_minor=str(int(equity)),status="balanced" if gap==0 else "unbalanced")]
    return {"rows":rows,"missing_fields":[]}


class LoanSourceMapping(BaseModel):
    """Owner-confirmed loan terms/policies; no inferred fee or bank defaults."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    loan_id: str = Field(min_length=1, max_length=100)
    principal: str = Field(min_length=1, max_length=100)
    annual_rate: str = Field(min_length=1, max_length=100)
    months: str = Field(min_length=1, max_length=100)
    currency: str = Field(min_length=1, max_length=100)
    fixed_fee: str = Field(min_length=1, max_length=100)
    fee_treatment: str = Field(min_length=1, max_length=100)
    minor_units: str = Field(min_length=1, max_length=100)
    rounding: str = Field(min_length=1, max_length=100)
    final_payment: str = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def distinct_columns(self):
        names = list(self.model_dump().values())
        if len(set(names)) != len(names):
            raise ValueError("loan roles require distinct confirmed columns")
        return self


class LoanSourceQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    operation: Literal["finance.loan"]
    mapping: LoanSourceMapping
    loan_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
    kind: Literal["payment", "balance", "interest", "principal"]
    index: int = Field(ge=0, le=600, strict=True)
    rate_scale: Literal["percent", "fraction"]
    rate_basis: Literal["nominal_annual_divided_by_12"]
    timing: Literal["month_end"]
    delimiter: Literal[",", ";", "\t", "|"] = ","
    data_format: Literal["delimited", "json", "xls", "xlsx", "sqlite", "sql"] = "delimited"
    sheet: str | None = Field(default=None, max_length=100)

    @model_validator(mode="after")
    def requested_index(self):
        if self.kind == "payment" and self.index != 0:
            raise ValueError("regular payment uses index zero")
        if self.kind in {"interest", "principal"} and self.index < 1:
            raise ValueError("an explicit positive instalment index is required")
        return self


def _mapped_loan_row(raw, query, *, readback):
    reader = _table_rows(raw, query.delimiter, query.data_format, query.sheet)
    names = next(reader, [])
    required = set(query.mapping.model_dump().values())
    if len(names) != len(set(names)) or len(names) > MAX_COLUMNS or not required.issubset(names):
        raise ValueError("missing or ambiguous loan contract columns")
    candidates = []
    connection = sqlite3.connect(":memory:") if readback else None
    try:
        if connection:
            connection.execute("PRAGMA trusted_schema=OFF")
            connection.execute("CREATE TABLE loans (id TEXT, payload TEXT)")
        for count, cells in enumerate(reader, 1):
            if count > MAX_ROWS or len(cells) != len(names):
                raise ValueError("loan reference table exceeds bounds")
            source = dict(zip(names, cells, strict=True))
            fields = {role: source[column] for role, column in query.mapping.model_dump().items()}
            if connection:
                connection.execute("INSERT INTO loans VALUES (?,?)", (fields["loan_id"], json.dumps(fields)))
            elif fields["loan_id"] == query.loan_id:
                candidates.append(fields)
        if connection:
            connection.execute("PRAGMA query_only=ON")
            candidates = [json.loads(row[0]) for row in connection.execute("SELECT payload FROM loans WHERE id = ?", (query.loan_id,)).fetchmany(2)]
        if len(candidates) != 1:
            raise ValueError("loan ID must resolve to exactly one authorized source row")
        return candidates[0]
    finally:
        if connection:
            connection.close()


def _half_up_minor(value):
    """Adapt donor finsandbox.money_cents integer ties-away-from-zero rule."""
    value = Fraction(value)
    whole, remainder = divmod(abs(value.numerator), value.denominator)
    result = whole + int(2*remainder >= value.denominator)
    return -result if value < 0 else result


def analyze_loan(raw, query, *, readback=False):
    """Source Loan ID -> explicit contract -> independent rounded schedule.

    R4 supplies lookup/annuity/half-up primitives, not a loan-fee convention.
    Fixed fee treatment and period/final rounding are mandatory source data.
    """
    from decimal import ROUND_HALF_UP, localcontext
    from app.youtab_chat.code_first import _loan_spec, _loan_result
    with localcontext() as context:
        context.prec = 110
        fields = _mapped_loan_row(raw, query, readback=readback)
        for role in ("principal", "annual_rate", "fixed_fee"):
            if not re.fullmatch(r"[0-9]{1,16}(?:\.[0-9]{1,16})?", fields[role].translate(_DIGITS)):
                raise ValueError("loan amount/rate must be exact stated nonnegative numbers")
        if not re.fullmatch(r"[A-Z]{3}", fields["currency"]) or not re.fullmatch(r"[0-6]", fields["minor_units"]):
            raise ValueError("loan currency/minor units required")
        if (fields["rounding"] != "half_up_per_period" or fields["final_payment"] != "adjust_last_payment"
                or fields["fee_treatment"] not in {"none", "upfront", "financed"}):
            raise ValueError("unsupported or unstated contractual fee/rounding policy")
        units = int(fields["minor_units"])
        scale = 10**units
        principal, fee, annual = (Decimal(fields[key].translate(_DIGITS)) for key in ("principal", "fixed_fee", "annual_rate"))
        if principal <= 0:
            raise ValueError("a positive stated loan principal is required")
        if fields["fee_treatment"] == "none" and fee != 0 or fields["fee_treatment"] == "upfront" and fee >= principal:
            raise ValueError("inconsistent fee treatment or nonpositive disbursement")
        if any(Fraction(value)*scale != int(value*scale) for value in (principal, fee)):
            raise ValueError("principal/fee require exact contractual minor units")
        effective = principal+fee if fields["fee_treatment"] == "financed" else principal
        net_disbursed = principal-fee if fields["fee_treatment"] == "upfront" else principal
        annual_percent = annual*100 if query.rate_scale == "fraction" else annual
        spec = _loan_spec(f"loan payment with principal {effective:f} {fields['currency']}, annual nominal rate {annual_percent:f}%, months {fields['months'].translate(_DIGITS)}")
        if spec is None or query.index > int(spec["months"]):
            raise ValueError("loan source terms/index exceed supported contract")
        base = _loan_result(spec)
        if base is None:
            raise ValueError("loan source numeric budget exceeded")
        months = int(spec["months"])
        selected = int(effective*scale) if query.kind == "balance" and query.index == 0 else None
        total_interest = 0
        opening = int(effective*scale)
        if readback:
            rate = annual_percent/1200
            payment = effective*rate/(1-(1+rate)**-months) if rate else effective/months
            quantum = Decimal(1).scaleb(-units)
            regular = payment.quantize(quantum, rounding=ROUND_HALF_UP)
            balance = effective
            for period in range(1, months+1):
                interest = (balance*rate).quantize(quantum, rounding=ROUND_HALF_UP)
                charged = balance+interest if period == months else regular
                repaid = charged-interest
                if repaid < 0 or repaid > balance or charged <= 0:
                    raise ValueError("rounded contract would overpay/underpay before its final instalment")
                balance -= repaid
                total_interest += int(interest*scale)
                if period == query.index:
                    selected = int((balance if query.kind == "balance" else interest if query.kind == "interest" else repaid)*scale)
            regular_minor, final_minor, closing = int(regular*scale), int(charged*scale), int(balance*scale)
        else:
            payment = Fraction(base.get("exact", base["value"]))
            regular_minor = _half_up_minor(payment*scale)
            balance = opening
            rate = Fraction(annual_percent)/1200
            for period in range(1, months+1):
                interest = _half_up_minor(Fraction(balance)*rate)
                charged = balance+interest if period == months else regular_minor
                repaid = charged-interest
                if repaid < 0 or repaid > balance or charged <= 0:
                    raise ValueError("rounded contract would overpay/underpay before its final instalment")
                balance -= repaid
                total_interest += interest
                if period == query.index:
                    selected = balance if query.kind == "balance" else interest if query.kind == "interest" else repaid
            final_minor, closing = charged, balance
        if closing != 0 or regular_minor <= 0:
            raise ArithmeticError("contractual schedule did not close")
        if query.kind == "payment":
            selected = regular_minor
        row = {"loan_id": query.loan_id, "kind": query.kind, "index": query.index,
               "amount_minor": str(selected), "currency": fields["currency"], "minor_units": units,
               "principal_minor": str(int(principal*scale)), "financed_principal_minor": str(opening),
               "fee_minor": str(int(fee*scale)), "fee_treatment": fields["fee_treatment"],
               "net_disbursed_minor": str(int(net_disbursed*scale)),
               "regular_payment_minor": str(regular_minor), "final_payment_minor": str(final_minor),
               "closing_balance_minor": str(closing), "total_interest_minor": str(total_interest),
               "annual_nominal_percent": format(annual_percent,"f"), "months": months,
               "rate_basis": query.rate_basis, "timing": query.timing,
               "rounding": fields["rounding"], "final_payment_policy": fields["final_payment"],
               "source_scope": "owner_confirmed_snapshot_not_external_contract_assurance", "apr": "NOT_CALCULATED"}
        return {"rows": [row], "missing_fields": []}


class PriceIndexQuery(BaseModel):
    """R4 finref._cpi inflation_pct; owner-confirmed comparable monthly indices."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    operation: Literal["finance.price-index"]
    mode: Literal["inflation", "real_net_income"] = "inflation"
    ledger_file_id: str | None = Field(default=None, min_length=1, max_length=64)
    ledger_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    ledger_version: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    series_column: str = Field(min_length=1, max_length=100)
    month_column: str = Field(min_length=1, max_length=100)
    value_column: str = Field(min_length=1, max_length=100)
    basis_column: str = Field(min_length=1, max_length=100)
    series: str = Field(min_length=1, max_length=128)
    index_basis: str = Field(min_length=1, max_length=128)
    from_month: str = Field(min_length=10, max_length=10)
    to_month: str = Field(min_length=10, max_length=10)
    delimiter: Literal[",", ";", "\t", "|"] = ","
    data_format: Literal["delimited", "json", "xls", "xlsx", "sqlite", "sql"] = "delimited"
    sheet: str | None = Field(default=None, max_length=100)

    @model_validator(mode="after")
    def explicit_months(self):
        for value in (self.from_month,self.to_month):
            parsed=date.fromisoformat(value)
            if parsed.isoformat()!=value or parsed.day!=1:
                raise ValueError("explicit ISO first-of-month required")
        if self.from_month==self.to_month:
            raise ValueError("two distinct explicit index months required")
        anchors = (self.ledger_file_id, self.ledger_sha256, self.ledger_version)
        if self.mode == "real_net_income":
            if not all(anchors):
                raise ValueError("real income requires a fully pinned confirmed journal source")
        elif any(value is not None for value in anchors):
            raise ValueError("unused journal source constraints are not accepted")
        columns=[self.series_column,self.month_column,self.value_column,self.basis_column]
        if len(set(columns))!=4:
            raise ValueError("index roles require distinct confirmed columns")
        return self


def analyze_price_index(raw,query,*,readback=False,ledger_observation=None):
    """Explicit ratio, not a forecast or externally authenticated official CPI.

    Python/Fraction primary versus fixed SQL/Decimal readback; no nearest-month,
    series fallback, automatic reversal or comparison across rebased indices.
    """
    from decimal import localcontext,ROUND_HALF_UP
    reader=_table_rows(raw,query.delimiter,query.data_format,query.sheet)
    names=next(reader,[])
    columns=[query.series_column,query.month_column,query.value_column,query.basis_column]
    if len(names)!=len(set(names)) or len(names)>MAX_COLUMNS or not set(columns).issubset(names):
        raise ValueError("unknown or ambiguous price-index columns")
    records=[]
    for count,cells in enumerate(reader,1):
        if count>MAX_ROWS or len(cells)!=len(names):
            raise ValueError("price-index table exceeds bounds")
        row=dict(zip(names,cells,strict=True))
        if row[query.series_column]!=query.series:
            continue
        month=row[query.month_column]
        if date.fromisoformat(month).isoformat()!=month or not month.endswith("-01"):
            raise ValueError("price-index row requires ISO monthly date")
        if month in (query.from_month,query.to_month):
            value=row[query.value_column].translate(_DIGITS)
            if (not re.fullmatch(r"[0-9]{1,16}(?:\.[0-9]{1,8})?",value)
                    or Fraction(value)<=0 or row[query.basis_column]!=query.index_basis):
                raise ValueError("positive comparable index values and explicit common basis required")
            records.append((month,value))
    if readback:
        with sqlite3.connect(":memory:") as db:
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("CREATE TABLE indices (month TEXT,value TEXT)")
            db.executemany("INSERT INTO indices VALUES (?,?)",records)
            db.execute("PRAGMA query_only=ON")
            start=db.execute("SELECT value FROM indices WHERE month = ?",(query.from_month,)).fetchmany(2)
            end=db.execute("SELECT value FROM indices WHERE month = ?",(query.to_month,)).fetchmany(2)
    else:
        start=[(v,) for m,v in records if m==query.from_month]
        end=[(v,) for m,v in records if m==query.to_month]
    if len(start)!=1 or len(end)!=1:
        raise ValueError("each index month must resolve to exactly one confirmed source row")
    a,b=start[0][0],end[0][0]
    with localcontext() as context:
        context.prec=80
        if readback:
            da,db=Decimal(a),Decimal(b)
            decimal=(db-da)*100/da
            # Independently build integer coefficients for exact response identity.
            scale=10**max(max(-da.as_tuple().exponent,0),max(-db.as_tuple().exponent,0))
            exact=Fraction((int(db*scale)-int(da*scale))*100,int(da*scale))
        else:
            exact=(Fraction(b)/Fraction(a)-1)*100
            decimal=Decimal(exact.numerator)/exact.denominator
        approx=decimal.quantize(Decimal("0.000000000001"),rounding=ROUND_HALF_UP)
        if abs(Fraction(approx)-exact)>Fraction(1,2*10**12):
            raise ValueError("independent index ratio display check failed")
        shown=format(approx,"f").rstrip("0").rstrip(".") if approx else "0"
        result = {"rows":[{"series":query.series,"index_basis":query.index_basis,
                         "from_month":query.from_month,"to_month":query.to_month,
                         "index_from":format(Decimal(a).normalize(),"f"),"index_to":format(Decimal(b).normalize(),"f"),
                         "percent_exact":str(exact),"percent_approximation":shown,
                         "approximation_decimal_places":12,"display_rounding":"half_up_only_not_source_rounding",
                         "basis":"(index_to/index_from-1)*100","status":"computed",
                         "source_scope":"owner_confirmed_snapshot_not_official_index_assurance"}],"missing_fields":[]}
        if query.mode == "real_net_income":
            if not ledger_observation or len(ledger_observation.get("rows", [])) != 1:
                raise ValueError("verified-source journal computation required")
            ledger = ledger_observation["rows"][0]
            if ledger.get("mode") != "net_income" or ledger.get("period_start") != query.from_month:
                raise ValueError("journal income must match the source index month")
            nominal = int(ledger["amount_minor"])
            units = ledger["minor_units"]
            if readback:
                da,db = Decimal(a),Decimal(b)
                scaled_a,scaled_b = int(da*scale),int(db*scale)
                restated = Fraction(nominal*scaled_b,10**units*scaled_a)
                decimal = Decimal(nominal)/10**units*db/da
            else:
                restated = Fraction(nominal,10**units)*Fraction(b)/Fraction(a)
                decimal = Decimal(restated.numerator)/restated.denominator
            approximation = decimal.quantize(Decimal("0.000000000001"),rounding=ROUND_HALF_UP)
            if abs(Fraction(approximation)-restated)>Fraction(1,2*10**12):
                raise ValueError("restated income independent display check failed")
            shown = format(approximation,"f").rstrip("0").rstrip(".") if approximation else "0"
            result["rows"][0].update(
                mode="real_net_income", nominal_income_minor=str(nominal),
                currency=ledger["currency"], minor_units=units,
                income_period_start=ledger["period_start"], income_period_end=ledger["as_of"],
                restated_amount_exact_major=str(restated), restated_amount_approximation_major=shown,
                restatement_basis="net_income_from_month*index_to/index_from",
                ledger_source_id="upload-"+query.ledger_file_id, ledger_source_version=query.ledger_version,
                source_scope="two_owner_confirmed_snapshots_not_official_accounting_assurance",
            )
        elif ledger_observation is not None:
            raise ValueError("unused journal computation is not accepted")
        return result



class DatedFXQuery(BaseModel):
    """Explicit directional dated rate; no implicit inversion or nearest-month fallback."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    operation: Literal["finance.dated-fx"]
    mode: Literal["convert_amount", "revalue_account"]
    mapping: dict[Literal["date", "base", "quote", "rate"], str]
    base_currency: str = Field(pattern=r"^[A-Z]{3}$")
    quote_currency: str = Field(pattern=r"^[A-Z]{3}$")
    as_of: str = Field(min_length=10, max_length=10)
    rate_policy: Literal["exact_day", "month_close"]
    rate_basis: Literal["target_per_source_unit"]
    amount: str | None = Field(default=None, pattern=r"^[+-]?[0-9]{1,16}(?:\.[0-9]{1,6})?$")
    ledger_file_id: str | None = Field(default=None, min_length=1, max_length=64)
    ledger_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    ledger_version: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    delimiter: Literal[",", ";", "\t", "|"] = ","
    data_format: Literal["delimited", "json", "xls", "xlsx", "sqlite", "sql"] = "delimited"
    sheet: str | None = Field(default=None, max_length=100)

    @model_validator(mode="after")
    def explicit_rate_contract(self):
        import calendar
        day = date.fromisoformat(self.as_of)
        if day.isoformat() != self.as_of or self.base_currency == self.quote_currency:
            raise ValueError("explicit ISO date and distinct currencies required")
        if self.rate_policy == "month_close" and day.day != calendar.monthrange(day.year,day.month)[1]:
            raise ValueError("month-close requires explicit calendar month end")
        if (set(self.mapping) != {"date","base","quote","rate"}
                or len(set(self.mapping.values())) != 4
                or any(not 1 <= len(v) <= 100 for v in self.mapping.values())):
            raise ValueError("distinct confirmed FX columns required")
        anchors = (self.ledger_file_id,self.ledger_sha256,self.ledger_version)
        if self.mode == "revalue_account":
            if not all(anchors) or self.amount is not None:
                raise ValueError("revaluation requires pinned account source, never a supplied amount")
        elif self.amount is None or any(v is not None for v in anchors):
            raise ValueError("conversion requires exactly the stated amount, no unused source anchors")
        return self


class BudgetQuery(BaseModel):
    """Confirmed monthly lines; never compare a partial budget to all GL expenses."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    operation: Literal["finance.budget"]
    mode: Literal["line_amount", "cost_variance", "revenue_variance"]
    mapping: dict[Literal["month", "line", "side", "amount", "currency"], str]
    month: str = Field(min_length=10, max_length=10)
    period: Literal["month","fiscal_ytd_completed_months"] = "month"
    fiscal_year_start: str | None = Field(default=None,min_length=10,max_length=10)
    as_of: str | None = Field(default=None,min_length=10,max_length=10)
    side: Literal["revenue", "cost"]
    line: str | None = Field(default=None, min_length=1, max_length=128)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    minor_units: int = Field(ge=0, le=6, strict=True)
    ledger_file_id: str | None = Field(default=None, min_length=1, max_length=64)
    ledger_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    ledger_version: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    invoice_file_id: str | None = Field(default=None, min_length=1, max_length=64)
    invoice_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    invoice_version: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    delimiter: Literal[",", ";", "\t", "|"] = ","
    data_format: Literal["delimited", "json", "xls", "xlsx", "sqlite", "sql"] = "delimited"
    sheet: str | None = Field(default=None, max_length=100)

    @model_validator(mode="after")
    def explicit_budget_contract(self):
        day = date.fromisoformat(self.month)
        if day.isoformat() != self.month or day.day != 1:
            raise ValueError("explicit first-of-month required")
        if (set(self.mapping) != {"month","line","side","amount","currency"}
                or len(set(self.mapping.values())) != 5
                or any(not 1 <= len(v) <= 100 for v in self.mapping.values())):
            raise ValueError("distinct confirmed budget columns required")
        ledger = (self.ledger_file_id,self.ledger_sha256,self.ledger_version)
        invoice = (self.invoice_file_id,self.invoice_sha256,self.invoice_version)
        if self.mode == "cost_variance":
            if self.side != "cost" or self.line is not None or not all(ledger) or any(v is not None for v in invoice):
                raise ValueError("cost variance requires all cost lines and only pinned monthly expense source")
        elif self.mode == "revenue_variance":
            if self.side != "revenue" or self.line is not None or not all(invoice) or any(v is not None for v in ledger):
                raise ValueError("revenue variance requires all revenue lines and only pinned invoice-subtotal source")
        elif any(v is not None for v in ledger+invoice):
            raise ValueError("budget lookup cannot drop actual-source constraints")
        self.period_bounds()
        return self


    def period_bounds(self):
        import calendar
        from datetime import timedelta
        start = date.fromisoformat(self.month)
        if self.period == "month":
            if self.fiscal_year_start is not None or self.as_of is not None:
                raise ValueError("unused fiscal/as-of constraints are not accepted")
            return start,date(start.year,start.month,calendar.monthrange(start.year,start.month)[1])
        if self.fiscal_year_start is None or self.as_of is None:
            raise ValueError("organization-confirmed fiscal year start and explicit as_of required")
        fiscal = date.fromisoformat(self.fiscal_year_start)
        asof = date.fromisoformat(self.as_of)
        if (fiscal.isoformat()!=self.fiscal_year_start or asof.isoformat()!=self.as_of
                or fiscal.day!=1 or fiscal!=start or not fiscal<=asof<date(fiscal.year+1,fiscal.month,1)):
            raise ValueError("complete monthly source cannot infer/split a fiscal start or cross fiscal years")
        end = asof if asof.day==calendar.monthrange(asof.year,asof.month)[1] else date(asof.year,asof.month,1)-timedelta(days=1)
        if end<fiscal:
            raise ValueError("no completed fiscal month at requested date")
        return fiscal,end


def _reference_rows(raw, query, *, policy=False, allocations=False, settlements=False):
    """Same bounded table parser; pure data mapping, never a tool executor."""
    prefix = "settlement_" if settlements else "allocation_" if allocations else "policy_" if policy else ""
    mapping = getattr(query,prefix+"mapping")
    reader = _table_rows(raw,getattr(query,prefix+"delimiter"),
                         getattr(query,prefix+"data_format"),getattr(query,prefix+"sheet"))
    names = next(reader,[])
    if len(names) != len(set(names)) or len(names) > MAX_COLUMNS or not set(mapping.values()).issubset(names):
        raise ValueError("unknown or ambiguous reference columns")
    for count,cells in enumerate(reader,1):
        if count > MAX_ROWS or len(cells) != len(names):
            raise ValueError("reference table exceeds bounds")
        row = dict(zip(names,cells,strict=True))
        yield {key:row[column] for key,column in mapping.items()}


def analyze_dated_fx(raw,query,*,readback=False,ledger_observation=None):
    """R4 exact-day/month-close rate policy, with independent fixed SQL lookup."""
    from decimal import localcontext,ROUND_HALF_UP
    rates = []
    for row in _reference_rows(raw,query):
        if (row["base"],row["quote"]) != (query.base_currency,query.quote_currency):
            continue
        day = date.fromisoformat(row["date"])
        value = row["rate"].translate(_DIGITS)
        if day.isoformat() != row["date"] or not re.fullmatch(r"[0-9]{1,16}(?:\.[0-9]{1,16})?",value) or Fraction(value) <= 0:
            raise ValueError("positive finite exact rate and ISO source date required")
        rates.append((row["date"],value))
    if readback:
        with sqlite3.connect(":memory:") as db:
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("CREATE TABLE rates (day TEXT,value TEXT)")
            db.executemany("INSERT INTO rates VALUES (?,?)",rates)
            db.execute("PRAGMA query_only=ON")
            if query.rate_policy == "exact_day":
                chosen = query.as_of
            else:
                chosen = db.execute("SELECT MAX(day) FROM rates WHERE day >= ? AND day <= ?",(query.as_of[:7]+"-01",query.as_of)).fetchone()[0]
            selected = db.execute("SELECT day,value FROM rates WHERE day = ?",(chosen,)).fetchmany(2)
    else:
        eligible = [d for d,v in rates if d <= query.as_of and d[:7] == query.as_of[:7]]
        chosen = query.as_of if query.rate_policy == "exact_day" else max(eligible,default=None)
        selected = [(d,v) for d,v in rates if d == chosen]
    if len(selected) != 1:
        raise ValueError("exactly one rate on selected date required; no inversion/cross-month fallback")
    rate_day,rate = selected[0]
    if query.mode == "revalue_account":
        if not ledger_observation or len(ledger_observation.get("rows",[])) != 1:
            raise ValueError("confirmed account balance computation required")
        source = ledger_observation["rows"][0]
        if source.get("mode") != "account_balance" or source["currency"] != query.base_currency or source["as_of"] != query.as_of:
            raise ValueError("account balance currency/date mismatch")
        amount = Fraction(int(source["amount_minor"]),10**source["minor_units"])
    else:
        if ledger_observation is not None:
            raise ValueError("unused account data")
        amount = Fraction(query.amount)
    with localcontext() as context:
        context.prec = 100
        dec_amount = (Decimal(source["amount_minor"])/10**source["minor_units"] if query.mode == "revalue_account" else Decimal(query.amount))
        decimal = dec_amount*Decimal(rate)
        exact = Fraction(decimal) if readback else amount*Fraction(rate)
        if exact != Fraction(decimal):
            raise ArithmeticError("FX independent decimal/fraction mismatch")
        shown = decimal.quantize(Decimal("0.000000000001"),rounding=ROUND_HALF_UP)
        row = {"mode":query.mode,"base_currency":query.base_currency,"quote_currency":query.quote_currency,
               "as_of":query.as_of,"rate_policy":query.rate_policy,"selected_rate_date":rate_day,"rate_basis":query.rate_basis,
               "rate":rate,"source_amount_exact_major":str(amount),"target_amount_exact_major":str(exact),
               "target_amount_approximation_major":format(shown,"f"),"approximation_decimal_places":12,
               "rounding":"display_only_no_contractual_currency_rounding","status":"computed",
               "source_scope":"owner_confirmed_rate_snapshot_not_official_FX_assurance"}
        if query.mode == "revalue_account":
            row.update(ledger_source_id="upload-"+query.ledger_file_id,ledger_source_version=query.ledger_version,account=source["account"])
        return {"rows":[row],"missing_fields":[]}


def analyze_budget(raw,query,*,readback=False,ledger_observation=None):
    """R4 monthly budget lines / all-cost GL variance, no inferred account-line join."""
    from decimal import localcontext
    with localcontext() as context:
        context.prec = 80
        start,end = query.period_bounds()
        lines = []
        seen = set()
        month_keys = {}
        for row in _reference_rows(raw,query):
            month = date.fromisoformat(row["month"])
            if month.isoformat() != row["month"] or month.day != 1:
                raise ValueError("budget rows require ISO monthly dates")
            if not start.isoformat() <= row["month"] <= end.isoformat() or row["currency"] != query.currency:
                continue
            line,side,value = row["line"],row["side"],row["amount"].translate(_DIGITS)
            if not line.strip() or line.strip() == "?" or len(line) > 128 or side not in {"revenue","cost"}:
                raise ValueError("confirmed labels and sides required for every monthly budget line")
            if (row["month"],line,side) in seen:
                raise ValueError("duplicate monthly budget line requires explicit source rollup")
            seen.add((row["month"],line,side))
            month_keys.setdefault(row["month"],set()).add((line,side))
            if not re.fullmatch(r"[0-9]{1,16}(?:\.[0-9]{1,6})?",value):
                raise ValueError("nonnegative exact budget amount required")
            minor = Decimal(value)*10**query.minor_units if readback else Fraction(value)*10**query.minor_units
            if minor != int(minor):
                raise ValueError("budget fractional minor units require explicit source rounding")
            lines.append((row["month"],line,side,str(int(minor))))
        if query.period == "fiscal_ytd_completed_months":
            months = []
            current = start
            while current <= end:
                months.append(current.isoformat())
                current = date(current.year+(current.month==12),current.month%12+1,1)
            if (not months or any(not month_keys.get(month) for month in months)
                    or any(month_keys[month] != month_keys[months[0]] for month in months)):
                raise ValueError("every completed month needs identical confirmed budget line/side sets")
        if readback:
            with sqlite3.connect(":memory:") as db:
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("CREATE TABLE budget (month TEXT,line TEXT,side TEXT,amount TEXT)")
                db.executemany("INSERT INTO budget VALUES (?,?,?,?)",lines)
                db.execute("PRAGMA query_only=ON")
                selected = db.execute("SELECT amount FROM budget WHERE month BETWEEN ? AND ? AND side = ? AND (? IS NULL OR line = ?)",(start.isoformat(),end.isoformat(),query.side,query.line,query.line)).fetchall()
                total = int(sum((Decimal(r[0]) for r in selected),Decimal(0)))
        else:
            selected = [r for r in lines if r[2] == query.side and (query.line is None or r[1] == query.line)]
            total = sum((int(r[3]) for r in selected),0)
        if not selected:
            raise ValueError("budget month/side/line missing; zero is not inferred")
        row = {"mode":query.mode,"month":query.month,"side":query.side,
               "line_scope":"all_confirmed_side_lines" if query.line is None else "named_line",
               "currency":query.currency,"minor_units":query.minor_units,"line_count":len(selected),
               "budget_minor":str(total),"status":"computed","source_scope":"owner_confirmed_snapshot_not_budget_approval_assurance"}
        if query.period == "fiscal_ytd_completed_months":
            row.update(period=query.period,period_start=start.isoformat(),period_end=end.isoformat(),
                       fiscal_year_start=query.fiscal_year_start,as_of=query.as_of,included_month_count=len(months))
        if query.line is not None:
            row["line"] = query.line
        if query.mode in {"cost_variance","revenue_variance"}:
            if not ledger_observation or len(ledger_observation.get("rows",[])) != 1:
                raise ValueError("confirmed monthly actual-source computation required")
            source = ledger_observation["rows"][0]
            revenue = query.mode == "revenue_variance"
            if (source.get("mode") != ("invoice_subtotal" if revenue else "expense_total")
                    or source["period_start"] != query.month or source.get("as_of") != end.isoformat()
                    or source["currency"] != query.currency
                    or source["minor_units"] != query.minor_units):
                raise ValueError("actual source scope mismatch")
            actual = int(source["amount_minor"])
            variance = int(Decimal(actual)-Decimal(total)) if readback else actual-total
            row.update(actual_minor=str(actual),variance_minor=str(variance),
                       basis="actual_invoice_subtotals_minus_all_revenue_budget" if revenue else "actual_expenses_minus_all_cost_budget",
                       status=("above_budget" if variance > 0 else "below_budget" if variance < 0 else "on_budget") if revenue else ("over_budget" if variance > 0 else "under_budget" if variance < 0 else "on_budget"))
            if revenue:
                row.update(invoice_source_id="upload-"+query.invoice_file_id,invoice_source_version=query.invoice_version)
            else:
                row.update(ledger_source_id="upload-"+query.ledger_file_id,ledger_source_version=query.ledger_version)
        elif ledger_observation is not None:
            raise ValueError("unused expense computation")
        return {"rows":[row],"missing_fields":[]}


class InvoiceSubtotalQuery(BaseModel):
    """Explicit net-subtotal or recorded-tax snapshot, never statutory assessment."""
    model_config = ConfigDict(extra="forbid",frozen=True)
    operation: Literal["finance.invoice-subtotal","finance.invoice-tax"]
    mapping: dict[Literal["record_id","date","subtotal","tax","currency"],str]
    month: str = Field(min_length=10,max_length=10)
    period_end: str | None = Field(default=None,min_length=10,max_length=10)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    minor_units: int = Field(ge=0,le=6,strict=True)
    subtotal_basis: Literal["net_before_tax"] | None = None
    tax_basis: Literal["signed_recorded_invoice_tax"] | None = None
    record_id: str | None = Field(default=None,min_length=1,max_length=128)
    credit_note_basis: Literal["signed_subtotals_included","signed_tax_included"]
    coverage_complete: bool = Field(strict=True)
    delimiter: Literal[",",";","\t","|"] = ","
    data_format: Literal["delimited","json","xls","xlsx","sqlite","sql"] = "delimited"
    sheet: str | None = Field(default=None,max_length=100)

    @model_validator(mode="after")
    def explicit_invoice_contract(self):
        day = date.fromisoformat(self.month)
        if day.isoformat() != self.month or day.day != 1 or not self.coverage_complete:
            raise ValueError("explicit month and declared complete invoice coverage required")
        tax = self.operation == "finance.invoice-tax"
        if (tax and (self.subtotal_basis is not None or self.tax_basis != "signed_recorded_invoice_tax" or self.credit_note_basis != "signed_tax_included")
                or not tax and (self.subtotal_basis != "net_before_tax" or self.tax_basis is not None or self.record_id is not None or self.credit_note_basis != "signed_subtotals_included")
                or self.record_id is not None and self.record_id != self.record_id.strip()):
            raise ValueError("explicit tax/subtotal basis and exact record scope required;never substitute tax for revenue")
        measure = "tax" if tax else "subtotal"
        if (set(self.mapping) != {"record_id","date",measure,"currency"}
                or len(set(self.mapping.values())) != 4
                or any(not 1 <= len(v) <= 100 for v in self.mapping.values())):
            raise ValueError("distinct confirmed invoice columns required")
        self.period_bounds()
        return self

    def period_bounds(self):
        import calendar
        start = date.fromisoformat(self.month)
        end = (date(start.year,start.month,calendar.monthrange(start.year,start.month)[1])
               if self.period_end is None else date.fromisoformat(self.period_end))
        months = (end.year-start.year)*12+end.month-start.month+1
        if (self.period_end is not None and end.isoformat()!=self.period_end
                or not 1<=months<=12 or end<start
                or end.day!=calendar.monthrange(end.year,end.month)[1]):
            raise ValueError("invoice coverage needs 1..12 complete months with explicit month-end")
        return start,end


def analyze_invoice_subtotal(raw,query,*,readback=False):
    from decimal import localcontext
    with localcontext() as context:
        context.prec = 80
        tax = query.operation == "finance.invoice-tax"
        measure = "tax" if tax else "subtotal"
        _,end_day = query.period_bounds()
        end = end_day.isoformat()
        rows = []
        seen = set()
        for row in _reference_rows(raw,query):
            if row["currency"] != query.currency:
                continue
            issued = date.fromisoformat(row["date"])
            if issued.isoformat() != row["date"]:
                raise ValueError("explicit invoice ISO date required")
            rid,value = row["record_id"],row[measure].translate(_DIGITS)
            if not rid.strip() or tax and rid != rid.strip() or len(rid) > 128 or rid in seen:
                raise ValueError("unique explicit invoice/credit-note IDs required")
            seen.add(rid)
            if not re.fullmatch(r"[+-]?[0-9]{1,16}(?:\.[0-9]{1,6})?",value):
                raise ValueError("exact signed recorded invoice amount required")
            number = Decimal(value) if readback else Fraction(value)
            minor = number*10**query.minor_units
            if minor != int(minor):
                raise ValueError("invoice fractional minor units need explicit source rounding")
            rows.append((rid,row["date"],str(int(minor))))
        if readback:
            with sqlite3.connect(":memory:") as db:
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("CREATE TABLE invoices (id TEXT PRIMARY KEY,day TEXT,amount TEXT)")
                db.executemany("INSERT INTO invoices VALUES (?,?,?)",rows)
                db.execute("PRAGMA query_only=ON")
                selected = db.execute("SELECT amount FROM invoices WHERE day BETWEEN ? AND ? AND (? IS NULL OR id=?)",(query.month,end,query.record_id,query.record_id)).fetchall()
                amount = int(sum((Decimal(r[0]) for r in selected),Decimal(0)))
        else:
            selected = [r for r in rows if query.month <= r[1] <= end and (query.record_id is None or r[0] == query.record_id)]
            amount = sum((int(r[2]) for r in selected),0)
        if not selected:
            raise ValueError("invoice period missing; zero is not inferred")
        if tax:
            return {"rows":[{"mode":"invoice_recorded_tax","currency":query.currency,"minor_units":query.minor_units,
                "period_start":query.month,"as_of":end,"amount_minor":str(amount),"row_count":len(selected),
                "record_scope":"exact_record" if query.record_id is not None else "all_confirmed_period_records",
                **({"record_id":query.record_id} if query.record_id is not None else {}),
                "basis":"signed_recorded_invoice_tax_not_tax_liability","status":"computed",
                "coverage":"owner_declared_invoice_tax_snapshot_not_statutory_assessment"}],"missing_fields":[]}
        return {"rows":[{"mode":"invoice_subtotal","currency":query.currency,"minor_units":query.minor_units,
                         "period_start":query.month,"as_of":end,"amount_minor":str(amount),"row_count":len(selected),
                         "basis":"signed_invoice_subtotals_net_before_tax","status":"computed",
                         "coverage":"owner_declared_invoice_snapshot_not_revenue_recognition_assurance"}],"missing_fields":[]}


class AssetPolicyQuery(BaseModel):
    model_config = ConfigDict(extra="forbid",frozen=True)
    operation: Literal["finance.asset-policy"]
    asset_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
    expected_category: str = Field(min_length=1,max_length=128)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    period: Literal["annual","monthly"]
    mapping: dict[Literal["asset_id","category","cost","currency"],str]
    policy_mapping: dict[Literal["category","life_years","salvage_fraction"],str]
    policy_file_id: str = Field(min_length=1,max_length=64)
    policy_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    policy_version: str = Field(pattern=r"^[a-f0-9]{64}$")
    delimiter: Literal[",",";","\t","|"] = ","
    data_format: Literal["delimited","json","xls","xlsx","sqlite","sql"] = "delimited"
    sheet: str | None = Field(default=None,max_length=100)
    policy_delimiter: Literal[",",";","\t","|"] = ","
    policy_data_format: Literal["delimited","json","xls","xlsx","sqlite","sql"] = "delimited"
    policy_sheet: str | None = Field(default=None,max_length=100)

    @model_validator(mode="after")
    def explicit_asset_policy(self):
        if not self.expected_category.strip() or self.expected_category.strip() == "?":
            raise ValueError("explicit confirmed asset category required")
        for mapping,keys in ((self.mapping,{"asset_id","category","cost","currency"}),
                             (self.policy_mapping,{"category","life_years","salvage_fraction"})):
            if set(mapping) != keys or len(set(mapping.values())) != len(keys) or any(not 1 <= len(v) <= 100 for v in mapping.values()):
                raise ValueError("distinct confirmed asset and policy roles required")
        return self


def analyze_asset_policy(raw,policy_raw,query,*,readback=False):
    """R4 finref._policy; no inferred category, salvage, legal policy or dates."""
    from decimal import localcontext,ROUND_HALF_UP
    assets = list(_reference_rows(raw,query))
    policies = list(_reference_rows(policy_raw,query,policy=True))
    if readback:
        with sqlite3.connect(":memory:") as db:
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("CREATE TABLE assets (id TEXT,payload TEXT)")
            db.execute("CREATE TABLE policies (category TEXT,payload TEXT)")
            db.executemany("INSERT INTO assets VALUES (?,?)",[(r["asset_id"],json.dumps(r)) for r in assets])
            db.executemany("INSERT INTO policies VALUES (?,?)",[(r["category"],json.dumps(r)) for r in policies])
            db.execute("PRAGMA query_only=ON")
            assets = [json.loads(r[0]) for r in db.execute("SELECT payload FROM assets WHERE id = ?",(query.asset_id,)).fetchmany(2)]
            policies = [json.loads(r[0]) for r in db.execute("SELECT payload FROM policies WHERE category = ?",(query.expected_category,)).fetchmany(2)]
    else:
        assets = [r for r in assets if r["asset_id"] == query.asset_id]
        policies = [r for r in policies if r["category"] == query.expected_category]
    if len(assets) != 1 or len(policies) != 1:
        raise ValueError("one exact asset and one unique confirmed category policy required")
    asset,policy = assets[0],policies[0]
    if asset["category"] != query.expected_category or asset["currency"] != query.currency:
        raise ValueError("source asset category/currency conflict")
    cost,salvage,life = (asset["cost"].translate(_DIGITS),policy["salvage_fraction"].translate(_DIGITS),policy["life_years"].translate(_DIGITS))
    if (not re.fullmatch(r"[0-9]{1,16}(?:\.[0-9]{1,6})?",cost)
            or not re.fullmatch(r"[0-9]{1,2}(?:\.[0-9]{1,16})?",salvage)
            or not re.fullmatch(r"(?:[1-9][0-9]?|100)",life)
            or Fraction(cost) <= 0 or not 0 <= Fraction(salvage) <= 1):
        raise ValueError("positive cost,explicit1to100year life and0to1salvage fraction required")
    with localcontext() as context:
        context.prec = 100
        divisor = int(life)*(12 if query.period == "monthly" else 1)
        exact = Fraction(cost)*(1-Fraction(salvage))/divisor
        decimal = Decimal(cost)*(1-Decimal(salvage))/divisor
        shown = decimal.quantize(Decimal("0.000000000001"),rounding=ROUND_HALF_UP)
        if abs(Fraction(shown)-exact) > Fraction(1,2*10**12):
            raise ArithmeticError("independent policy arithmetic mismatch")
        return {"rows":[{"asset_id":query.asset_id,"category":query.expected_category,"currency":query.currency,
                         "method":"straight_line","period":query.period,"cost_major":cost,"life_years":int(life),
                         "salvage_fraction":str(Fraction(salvage)),"depreciation_exact_major":str(exact),
                         "depreciation_approximation_major":format(shown,"f"),"approximation_decimal_places":12,
                         "basis":"cost*(1-salvage_fraction)/life_years"+("/12" if query.period == "monthly" else ""),
                         "policy_source_id":"upload-"+query.policy_file_id,"policy_source_version":query.policy_version,
                         "source_scope":"owner_confirmed_policy_snapshot_not_legal_or_historical_schedule"}],"missing_fields":[]}


class ReceivablesQuery(BaseModel):
    """Owner-confirmed gross invoices and joined received-payment allocations."""
    model_config = ConfigDict(extra="forbid",frozen=True)
    operation: Literal["finance.receivables"]
    view: Literal["ageing","document_days"] = "ageing"
    age_basis: Literal["due_date","issue_date"] = "due_date"
    document_id: str | None = Field(default=None,min_length=1,max_length=128)
    as_of: str = Field(min_length=10,max_length=10)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    minor_units: int = Field(ge=0,le=6,strict=True)
    minimum_days: int = Field(default=1,ge=0,le=36500,strict=True)
    maximum_days: int | None = Field(default=None,ge=0,le=36500,strict=True)
    mapping: dict[Literal["invoice_id","issued","due","total","currency"],str]
    allocation_mapping: dict[Literal["allocation_id","invoice_id","received","amount","currency"],str]
    allocation_file_id: str = Field(min_length=1,max_length=64)
    allocation_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    allocation_version: str = Field(pattern=r"^[a-f0-9]{64}$")
    total_basis: Literal["gross_invoice_total"]
    allocation_basis: Literal["joined_received_payment_allocations"]
    coverage_complete: bool = Field(strict=True)
    allocation_coverage_complete: bool = Field(strict=True)
    delimiter: Literal[",",";","\t","|"] = ","
    data_format: Literal["delimited","json","xls","xlsx","sqlite","sql"] = "delimited"
    sheet: str | None = Field(default=None,max_length=100)
    allocation_delimiter: Literal[",",";","\t","|"] = ","
    allocation_data_format: Literal["delimited","json","xls","xlsx","sqlite","sql"] = "delimited"
    allocation_sheet: str | None = Field(default=None,max_length=100)

    @model_validator(mode="after")
    def explicit_receipt_contract(self):
        if (date.fromisoformat(self.as_of).isoformat()!=self.as_of
                or not self.coverage_complete or not self.allocation_coverage_complete
                or self.maximum_days is not None and self.maximum_days<self.minimum_days):
            raise ValueError("explicit as-of,complete coverage and ordered due-day range required")
        for mapping,keys in ((self.mapping,{"invoice_id","issued","due","total","currency"}),
                             (self.allocation_mapping,{"allocation_id","invoice_id","received","amount","currency"})):
            if set(mapping)!=keys or len(set(mapping.values()))!=len(keys) or any(not 1<=len(v)<=100 for v in mapping.values()):
                raise ValueError("distinct confirmed invoice and received-allocation columns required")
        if self.view=="document_days":
            if (self.document_id is None or self.document_id!=self.document_id.strip()
                    or self.minimum_days!=1 or self.maximum_days is not None or self.age_basis!="due_date"):
                raise ValueError("exact document ID required; unused due-window constraints refused")
        elif self.document_id is not None:
            raise ValueError("ageing view cannot drop a specific document constraint")
        return self


def analyze_receivables(raw,allocation_raw,query,*,readback=False):
    """R4 finops._ageing: no model arithmetic, current-clock or payment assumptions."""
    from decimal import localcontext
    with localcontext() as context:
        context.prec=80
        number=Decimal if readback else Fraction
        def minor(text):
            value=text.translate(_DIGITS)
            if not re.fullmatch(r"[0-9]{1,16}(?:\.[0-9]{1,6})?",value):
                raise ValueError("positive gross invoice/allocated payment amount required")
            amount=number(value)*10**query.minor_units
            if amount<=0 or amount!=int(amount):
                raise ValueError("positive exact minor units required; no implicit credit/rounding")
            return int(amount)
        def day(text):
            result=date.fromisoformat(text)
            if result.isoformat()!=text:raise ValueError("canonical ISO source date required")
            return result
        def identifier(text):
            if not text or text!=text.strip() or len(text)>128:raise ValueError("explicit bounded source ID required")
            return text
        invoices={}
        for row in _reference_rows(raw,query):
            rid=identifier(row["invoice_id"])
            issued,due=day(row["issued"]),day(row["due"])
            if rid in invoices or due<issued or row["currency"]!=query.currency:
                raise ValueError("unique single-currency invoices and due>=issue required")
            invoices[rid]=(str(issued),str(due),str(minor(row["total"])))
        if not invoices:raise ValueError("invoice snapshot absent; zero is not inferred")
        allocations=[];seen=set()
        for row in _reference_rows(allocation_raw,query,allocations=True):
            aid,rid=identifier(row["allocation_id"]),identifier(row["invoice_id"])
            received=day(row["received"])
            if (aid in seen or rid not in invoices or row["currency"]!=query.currency
                    or received<day(invoices[rid][0])):
                raise ValueError("duplicate/orphan/currency/date-invalid payment allocation")
            seen.add(aid)
            allocations.append((rid,str(received),str(minor(row["amount"]))))
        if readback:
            with sqlite3.connect(":memory:") as db:
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("CREATE TABLE invoices (id TEXT PRIMARY KEY,issued TEXT,due TEXT,total TEXT)")
                db.execute("CREATE TABLE allocations (invoice TEXT,received TEXT,amount TEXT)")
                db.executemany("INSERT INTO invoices VALUES (?,?,?,?)",[(rid,*values) for rid,values in invoices.items()])
                db.executemany("INSERT INTO allocations VALUES (?,?,?)",allocations)
                db.execute("PRAGMA query_only=ON")
                selected=db.execute("SELECT i.id,i.total,CAST(julianday(?) - julianday(CASE WHEN ?='issue_date' THEN i.issued ELSE i.due END) AS INTEGER),a.amount FROM invoices i LEFT JOIN allocations a ON a.invoice=i.id AND a.received<=? WHERE i.issued<=?",(query.as_of,query.age_basis,query.as_of,query.as_of)).fetchall()
            outstanding={}
            for rid,total,days,paid in selected:
                if rid not in outstanding:outstanding[rid]=[Decimal(total),days]
                if paid is not None:outstanding[rid][0]-=Decimal(paid)
        else:
            paid=defaultdict(Fraction)
            for rid,received,amount in allocations:
                if received<=query.as_of:paid[rid]+=Fraction(amount)
            outstanding={rid:[Fraction(total)-paid[rid],(day(query.as_of)-day(issued if query.age_basis=="issue_date" else due)).days]
                         for rid,(issued,due,total) in invoices.items() if issued<=query.as_of}
        if not outstanding:raise ValueError("no issued invoices at requested as-of")
        if any(amount<0 for amount,_ in outstanding.values()):raise ValueError("over-allocation requires explicit credit/refund policy")
        if query.view=="document_days":
            if query.document_id not in outstanding or outstanding[query.document_id][0]<=0:
                raise ValueError("exact open invoice not found at requested as-of")
            amount,days=outstanding[query.document_id]
            return {"rows":[{"mode":"document_days","side":"receivables","document_id":query.document_id,
                             "as_of":query.as_of,"currency":query.currency,"minor_units":query.minor_units,
                             "amount_minor":str(int(amount)),"calendar_days_past_due":max(0,days),"signed_calendar_days_since_due":days,
                             "allocation_source_id":"upload-"+query.allocation_file_id,"allocation_source_version":query.allocation_version,
                             "basis":"calendar_as_of_minus_due_clamped_at_zero",
                             "source_scope":"owner_declared_joined_receipt_snapshot_not_bank_or_credit_assurance"}],"missing_fields":[]}
        open_rows=[(amount,days) for amount,days in outstanding.values() if amount>0]
        if not open_rows:raise ValueError("no open invoices at requested as-of")
        selected=[amount for amount,days in open_rows if days>=query.minimum_days and (query.maximum_days is None or days<=query.maximum_days)]
        amount=sum(selected,number(0));whole=sum((v for v,_ in open_rows),number(0))
        return {"rows":[{"mode":"issue_date_ageing" if query.age_basis=="issue_date" else "due_date_ageing","as_of":query.as_of,"currency":query.currency,"minor_units":query.minor_units,
                         "minimum_days":query.minimum_days,"maximum_days":query.maximum_days,"amount_minor":str(int(amount)),
                         "open_total_minor":str(int(whole)),"document_count":len(selected),"open_document_count":len(open_rows),
                         "allocation_source_id":"upload-"+query.allocation_file_id,"allocation_source_version":query.allocation_version,
                         "basis":"gross_invoice_total_minus_allocations_received_on_or_before_as_of",
                         "source_scope":"owner_declared_joined_receipt_snapshot_not_bank_or_credit_assurance"}],"missing_fields":[]}


class CostAllocationQuery(BaseModel):
    model_config = ConfigDict(extra="forbid",frozen=True)
    operation: Literal["finance.allocate-cost"]
    driver: Literal["headcount","salary"]
    max_departments: int = Field(default=50,ge=1,le=50,strict=True)
    period_start: str = Field(min_length=10,max_length=10)
    as_of: str = Field(min_length=10,max_length=10)
    pool_account: str = Field(min_length=1,max_length=128)
    expense_category: str = Field(min_length=1,max_length=128)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    minor_units: int = Field(ge=0,le=6,strict=True)
    mapping: dict[Literal["department","value","as_of","unit"],str]
    coverage_complete: bool = Field(strict=True)
    ledger_file_id: str = Field(min_length=1,max_length=64)
    ledger_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    ledger_version: str = Field(pattern=r"^[a-f0-9]{64}$")
    delimiter: Literal[",",";","\t","|"] = ","
    data_format: Literal["delimited","json","xls","xlsx","sqlite","sql"] = "delimited"
    sheet: str | None = Field(default=None,max_length=100)

    @model_validator(mode="after")
    def explicit_pool_and_driver(self):
        start,end=date.fromisoformat(self.period_start),date.fromisoformat(self.as_of)
        if (start.isoformat()!=self.period_start or end.isoformat()!=self.as_of or not 0<=(end-start).days<=366
                or not self.coverage_complete):
            raise ValueError("explicit bounded period and complete departmental driver snapshot required")
        if (set(self.mapping)!={"department","value","as_of","unit"}
                or len(set(self.mapping.values()))!=4 or any(not 1<=len(v)<=100 for v in self.mapping.values())):
            raise ValueError("distinct confirmed department/weight/date/unit columns required")
        return self


def analyze_cost_allocation(raw,query,*,readback=False,ledger_observation=None):
    """R4 finops._allocation; exact shares, never inferred history or ledger posting."""
    from decimal import localcontext,ROUND_HALF_UP
    if not ledger_observation or len(ledger_observation.get("rows",[]))!=1:
        raise ValueError("confirmed expense-account computation required")
    pool=ledger_observation["rows"][0]
    if (pool.get("mode")!="expense_account_total" or pool.get("account")!=query.pool_account
            or pool.get("category")!=query.expense_category or pool.get("period_start")!=query.period_start
            or pool.get("as_of")!=query.as_of or pool.get("currency")!=query.currency or pool.get("minor_units")!=query.minor_units):
        raise ValueError("expense-account period/category/currency/source scope mismatch")
    amount=pool.get("amount_minor","")
    if not re.fullmatch(r"[0-9]{1,28}",amount) or int(amount)<=0:
        raise ValueError("positive confirmed cost pool required; no implicit credit allocation policy")
    values=[];seen=set();unit="people" if query.driver=="headcount" else query.currency
    for row in _reference_rows(raw,query):
        day=date.fromisoformat(row["as_of"])
        if day.isoformat()!=row["as_of"]:raise ValueError("canonical driver snapshot date required")
        if row["as_of"]!=query.as_of:continue
        department,value=row["department"],row["value"].translate(_DIGITS)
        if (not department or department!=department.strip() or len(department)>128 or department in seen
                or row["unit"]!=unit or not re.fullmatch(r"[0-9]{1,16}(?:\.[0-9]{1,6})?",value)):
            raise ValueError("unique departments and explicit nonnegative driver weights/units required")
        weight=Fraction(value)
        if (query.driver=="headcount" and weight.denominator!=1
                or query.driver=="salary" and (weight*10**query.minor_units).denominator!=1):
            raise ValueError("integer headcount or exact currency salary weights required")
        seen.add(department);values.append((department,value,row["as_of"]))
    if not 1<=len(values)<=query.max_departments:raise ValueError("complete driver snapshot requires1..50departments; no truncation")
    if readback:
        with sqlite3.connect(":memory:") as db:
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("CREATE TABLE drivers (department TEXT PRIMARY KEY,value TEXT,day TEXT)")
            db.executemany("INSERT INTO drivers VALUES (?,?,?)",values)
            db.execute("PRAGMA query_only=ON")
            values=db.execute("SELECT department,value,day FROM drivers WHERE day=? ORDER BY department",(query.as_of,)).fetchall()
    else:values.sort()
    with localcontext() as context:
        context.prec=100
        whole=sum((Fraction(v) for _,v,_ in values),Fraction(0))
        decimal_whole=sum((Decimal(v) for _,v,_ in values),Decimal(0))
        if whole<=0:raise ValueError("positive total driver weight required")
        rows=[];allocated=Fraction(0)
        for department,value,_ in values:
            exact=Fraction(amount)*Fraction(value)/whole
            candidate=Decimal(amount)*Decimal(value)/decimal_whole if readback else Decimal(exact.numerator)/Decimal(exact.denominator)
            shown=(candidate/10**query.minor_units).quantize(Decimal("0.000000000001"),rounding=ROUND_HALF_UP)
            if abs(Fraction(shown)*10**query.minor_units-exact)>Fraction(10**query.minor_units,2*10**12):
                raise ArithmeticError("independent allocation arithmetic mismatch")
            allocated+=exact
            rows.append({"department":department,"driver":query.driver,"driver_unit":unit,"driver_weight_exact":str(Fraction(value)),
                         "driver_total_exact":str(whole),"pool_account":query.pool_account,"expense_category":query.expense_category,
                         "pool_minor":amount,"amount_exact_minor":str(exact),"amount_approximation_major":format(shown,"f"),
                         "approximation_decimal_places":12,"currency":query.currency,"minor_units":query.minor_units,
                         "period_start":query.period_start,"as_of":query.as_of,"ledger_source_id":"upload-"+query.ledger_file_id,
                         "ledger_source_version":query.ledger_version,"basis":"cost_pool*confirmed_department_weight/whole_driver",
                         "rounding":"display_only_no_contractual_currency_rounding_or_posting",
                         "source_scope":"owner_confirmed_period_end_driver_snapshot_not_employee_or_salary_history"})
        if allocated!=Fraction(amount):raise ArithmeticError("allocation conservation mismatch")
        return {"rows":rows,"missing_fields":[]}


class PayablesQuery(BaseModel):
    """R4 bill ageing with explicit full-settlement dates, not partial payments."""
    model_config = ConfigDict(extra="forbid",frozen=True)
    operation: Literal["finance.payables"]
    view: Literal["ageing","document_days"] = "ageing"
    age_basis: Literal["due_date","issue_date"] = "due_date"
    document_id: str | None = Field(default=None,min_length=1,max_length=128)
    as_of: str = Field(min_length=10,max_length=10)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    minor_units: int = Field(ge=0,le=6,strict=True)
    minimum_days: int = Field(default=1,ge=0,le=36500,strict=True)
    maximum_days: int | None = Field(default=None,ge=0,le=36500,strict=True)
    mapping: dict[Literal["bill_id","issued","due","paid_at","total","currency"],str]
    settlement_basis: Literal["paid_at_full_settlement_only"]
    total_basis: Literal["gross_bill_total"]
    coverage_complete: bool = Field(strict=True)
    delimiter: Literal[",",";","\t","|"] = ","
    data_format: Literal["delimited","json","xls","xlsx","sqlite","sql"] = "delimited"
    sheet: str | None = Field(default=None,max_length=100)

    @model_validator(mode="after")
    def explicit_bill_contract(self):
        if (date.fromisoformat(self.as_of).isoformat()!=self.as_of or not self.coverage_complete
                or self.maximum_days is not None and self.maximum_days<self.minimum_days):
            raise ValueError("explicit as-of,complete bill snapshot and ordered due-day range required")
        if (set(self.mapping)!={"bill_id","issued","due","paid_at","total","currency"}
                or len(set(self.mapping.values()))!=6 or any(not 1<=len(v)<=100 for v in self.mapping.values())):
            raise ValueError("distinct confirmed gross-bill/full-settlement columns required")
        if self.view=="document_days":
            if (self.document_id is None or self.document_id!=self.document_id.strip()
                    or self.minimum_days!=1 or self.maximum_days is not None or self.age_basis!="due_date"):
                raise ValueError("exact document ID required; unused due-window constraints refused")
        elif self.document_id is not None:
            raise ValueError("ageing view cannot drop a specific document constraint")
        return self


def analyze_payables(raw,query,*,readback=False):
    """R4 finops._ageing AP: total of bills not fully settled at the explicit as-of."""
    from decimal import localcontext
    with localcontext() as context:
        context.prec=80
        number=Decimal if readback else Fraction
        records=[];seen=set()
        for row in _reference_rows(raw,query):
            rid=row["bill_id"]
            if not rid or rid!=rid.strip() or len(rid)>128 or rid in seen or row["currency"]!=query.currency:
                raise ValueError("unique explicit single-currency bill IDs required")
            seen.add(rid)
            days={}
            for field in ("issued","due","paid_at"):
                value=row[field]
                if field=="paid_at" and value=="":days[field]=None;continue
                parsed=date.fromisoformat(value)
                if parsed.isoformat()!=value:raise ValueError("canonical ISO bill/settlement date required")
                days[field]=parsed
            if days["due"]<days["issued"] or days["paid_at"] is not None and days["paid_at"]<days["issued"]:
                raise ValueError("bill due/settlement cannot precede issue")
            value=row["total"].translate(_DIGITS)
            if not re.fullmatch(r"[0-9]{1,16}(?:\.[0-9]{1,6})?",value):
                raise ValueError("positive gross bill total required; no inferred credit/refund")
            minor=number(value)*10**query.minor_units
            if minor<=0 or minor!=int(minor):raise ValueError("positive exact bill minor units required")
            records.append((rid,row["issued"],row["due"],row["paid_at"] or None,str(int(minor))))
        if not records:raise ValueError("bill snapshot missing; zero is not inferred")
        if readback:
            with sqlite3.connect(":memory:") as db:
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("CREATE TABLE bills (id TEXT PRIMARY KEY,issued TEXT,due TEXT,paid TEXT,total TEXT)")
                db.executemany("INSERT INTO bills VALUES (?,?,?,?,?)",records)
                db.execute("PRAGMA query_only=ON")
                opened=db.execute("SELECT id,total,CAST(julianday(?) - julianday(CASE WHEN ?='issue_date' THEN issued ELSE due END) AS INTEGER) FROM bills WHERE issued<=? AND (paid IS NULL OR paid>?)",(query.as_of,query.age_basis,query.as_of,query.as_of)).fetchall()
        else:
            opened=[(rid,total,(date.fromisoformat(query.as_of)-date.fromisoformat(issued if query.age_basis=="issue_date" else due)).days)
                    for rid,issued,due,paid,total in records if issued<=query.as_of and (paid is None or paid>query.as_of)]
        if not opened:raise ValueError("no open bills at requested as-of")
        if query.view=="document_days":
            matches=[(total,days) for rid,total,days in opened if rid==query.document_id]
            if len(matches)!=1:raise ValueError("exact open bill not found at requested as-of")
            total,days=matches[0]
            return {"rows":[{"mode":"document_days","side":"payables","document_id":query.document_id,
                             "as_of":query.as_of,"currency":query.currency,"minor_units":query.minor_units,
                             "amount_minor":str(total),"calendar_days_past_due":max(0,days),"signed_calendar_days_since_due":days,
                             "basis":"calendar_as_of_minus_due_clamped_at_zero","settlement_basis":query.settlement_basis,
                             "source_scope":"owner_declared_full_settlement_snapshot_no_partial_payments_or_credit_netting"}],"missing_fields":[]}
        selected=[number(total) for _,total,days in opened if days>=query.minimum_days and (query.maximum_days is None or days<=query.maximum_days)]
        amount=sum(selected,number(0));whole=sum((number(total) for _,total,_ in opened),number(0))
        return {"rows":[{"mode":"issue_date_ageing" if query.age_basis=="issue_date" else "due_date_ageing","side":"payables","as_of":query.as_of,"currency":query.currency,
                         "minor_units":query.minor_units,"minimum_days":query.minimum_days,"maximum_days":query.maximum_days,
                         "amount_minor":str(int(amount)),"open_total_minor":str(int(whole)),"document_count":len(selected),
                         "open_document_count":len(opened),"selected_share_exact_percent":str(Fraction(int(amount)*100,int(whole))),
                         "basis":"gross_bills_issued_by_as_of_with_no_full_settlement_by_as_of",
                         "settlement_basis":query.settlement_basis,
                         "source_scope":"owner_declared_full_settlement_snapshot_no_partial_payments_or_credit_netting"}],"missing_fields":[]}


class SettlementQuery(BaseModel):
    """Read-only, explicitly linked organizational credit/payment/refund history."""
    model_config = ConfigDict(extra="forbid",frozen=True)
    operation: Literal["finance.settlement"]
    side: Literal["receivables","payables"]
    view: Literal["document","party","parties","control"] = "document"
    document_id: str | None = Field(default=None,min_length=1,max_length=128)
    party_id: str | None = Field(default=None,min_length=1,max_length=128)
    party_coverage_complete: bool | None = Field(default=None,strict=True)
    order_by: Literal["party_id","due_desc","net_desc","credit_desc"] = "party_id"
    top_n: int | None = Field(default=None,ge=1,le=25,strict=True)
    ledger_file_id: str | None = Field(default=None,min_length=1,max_length=64)
    ledger_sha256: str | None = Field(default=None,pattern=r"^[a-f0-9]{64}$")
    ledger_version: str | None = Field(default=None,pattern=r"^[a-f0-9]{64}$")
    control_account: str | None = Field(default=None,min_length=1,max_length=128)
    as_of: str = Field(min_length=10,max_length=10)
    history_through: str = Field(min_length=10,max_length=10)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    minor_units: int = Field(ge=0,le=6,strict=True)
    balance_policy: Literal["gross_less_credits_less_settled_payments_plus_linked_refunds"]
    coverage_complete: bool = Field(strict=True)
    settlement_coverage_complete: bool = Field(strict=True)
    mapping: dict[Literal["document_id","party_id","issued","due","gross","currency"],str]
    settlement_mapping: dict[Literal["event_id","document_id","party_id","kind","effective","amount","currency","origin_id","status"],str]
    settlement_file_id: str = Field(min_length=1,max_length=64)
    settlement_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    settlement_version: str = Field(pattern=r"^[a-f0-9]{64}$")
    delimiter: Literal[",",";","\t","|"] = ","
    data_format: Literal["delimited","json","xls","xlsx","sqlite","sql"] = "delimited"
    sheet: str | None = Field(default=None,max_length=100)
    settlement_delimiter: Literal[",",";","\t","|"] = ","
    settlement_data_format: Literal["delimited","json","xls","xlsx","sqlite","sql"] = "delimited"
    settlement_sheet: str | None = Field(default=None,max_length=100)

    @model_validator(mode="after")
    def explicit_settlement_contract(self):
        for value in (self.as_of,self.history_through):
            if date.fromisoformat(value).isoformat()!=value:raise ValueError("canonical explicit history dates required")
        if (self.as_of>self.history_through or not self.coverage_complete or not self.settlement_coverage_complete
                or any(v is not None and v!=v.strip() for v in (self.document_id,self.party_id))):
            raise ValueError("confirmed document/party and complete history through as-of required")
        control=(self.ledger_file_id,self.ledger_sha256,self.ledger_version,self.control_account)
        if self.view=="control":
            if not all(control) or self.control_account!=self.control_account.strip() or self.order_by!="party_id" or self.top_n is not None:
                raise ValueError("control view requires exact pinned ledger/account and no dropped ranking constraint")
        elif any(v is not None for v in control):
            raise ValueError("non-control view cannot silently drop ledger constraints")
        if self.view=="document":
            if (self.document_id is None or self.party_id is None or self.party_coverage_complete is not None
                    or self.order_by!="party_id" or self.top_n is not None):
                raise ValueError("document view requires exact document+party and no dropped aggregation constraints")
        else:
            if self.document_id is not None or self.party_coverage_complete is not True:
                raise ValueError("aggregate requires additional confirmed complete party coverage,no hidden document filter")
            if self.view=="party":
                if self.party_id is None or self.order_by!="party_id" or self.top_n is not None:
                    raise ValueError("party view requires exact party and no ignored ranking constraints")
            elif self.party_id is not None:
                raise ValueError("all-party grouping cannot silently drop a party filter")
            if self.top_n is not None and self.order_by=="party_id":
                raise ValueError("Top-N requires explicit monetary ordering")
        for mapping,keys in ((self.mapping,{"document_id","party_id","issued","due","gross","currency"}),
                (self.settlement_mapping,{"event_id","document_id","party_id","kind","effective","amount","currency","origin_id","status"})):
            if set(mapping)!=keys or len(set(mapping.values()))!=len(keys) or any(not 1<=len(v)<=100 for v in mapping.values()):
                raise ValueError("distinct confirmed document and linked settlement columns required")
        return self


def analyze_settlement(raw,settlement_raw,query,*,readback=False,ledger_observation=None):
    """Pure document balance calculation; never issues credit notes or moves cash."""
    from decimal import localcontext
    if (query.view=="control")!=(ledger_observation is not None):
        raise ValueError("control observation must be present only for control view")
    with localcontext() as context:
        context.prec=80
        number=Decimal if readback else Fraction
        def identifier(value):
            if not value or value!=value.strip() or len(value)>128:raise ValueError("explicit bounded source ID required")
            return value
        def calendar_day(value):
            parsed=date.fromisoformat(value)
            if parsed.isoformat()!=value:raise ValueError("canonical source calendar date required")
            return value
        def minor(value):
            value=value.translate(_DIGITS)
            if not re.fullmatch(r"[0-9]{1,16}(?:\.[0-9]{1,6})?",value):raise ValueError("positive exact gross settlement amount required")
            scaled=number(value)*10**query.minor_units
            if scaled<=0 or scaled!=int(scaled):raise ValueError("positive exact minor units required; no implicit rounding")
            return str(int(scaled))
        documents={}
        for row in _reference_rows(raw,query):
            did,party=identifier(row["document_id"]),identifier(row["party_id"])
            issued,due=calendar_day(row["issued"]),calendar_day(row["due"])
            if did in documents or due<issued or issued>query.history_through or row["currency"]!=query.currency:
                raise ValueError("unique single-currency original document within declared history required")
            documents[did]=(party,issued,due,minor(row["gross"]))
        if not documents:raise ValueError("original document snapshot absent")
        events={};credits=defaultdict(int)
        for row in _reference_rows(settlement_raw,query,settlements=True):
            eid,did,party=(identifier(row[key]) for key in ("event_id","document_id","party_id"))
            kind,effective,origin=row["kind"],calendar_day(row["effective"]),row["origin_id"]
            if (eid in events or did not in documents or party!=documents[did][0] or row["currency"]!=query.currency
                    or not documents[did][1]<=effective<=query.history_through):
                raise ValueError("duplicate/orphan/cross-party/currency/date-invalid settlement event")
            if kind not in {"payment","credit_note","refund"} or row["status"]!=("issued" if kind=="credit_note" else "settled"):
                raise ValueError("only issued credit notes and confirmed settled payments/refunds supported")
            amount=minor(row["amount"])
            if kind=="payment" and origin!="":raise ValueError("root settled payment must not silently reverse another event")
            if kind=="credit_note":
                if origin!=did:raise ValueError("credit note must link exact original document")
                credits[did]+=int(amount)
                if credits[did]>int(documents[did][3]):raise ValueError("credits exceed original gross document")
            if kind=="refund":identifier(origin)
            events[eid]=(did,party,kind,effective,amount,origin)
        refunded=defaultdict(int)
        for _,(did,party,kind,effective,amount,origin) in events.items():
            if kind!="refund":continue
            original=events.get(origin)
            if (original is None or original[2]!="payment" or (did,party)!=original[:2] or effective<original[3]):
                raise ValueError("refund must link same-document/party settled payment on or before refund date")
            refunded[origin]+=int(amount)
            if refunded[origin]>int(original[4]):raise ValueError("cumulative refunds exceed original settled payment")
        if query.view!="document":
            return _party_settlement_observation(documents,events,query,readback=readback,ledger_observation=ledger_observation)
        if readback:
            class ExactSum:
                def __init__(self):self.total=Decimal(0)
                def step(self,value):self.total+=Decimal(value)
                def finalize(self):return str(self.total)
            with sqlite3.connect(":memory:") as db:
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("CREATE TABLE documents (id TEXT PRIMARY KEY,party TEXT,issued TEXT,due TEXT,gross TEXT)")
                db.execute("CREATE TABLE events (id TEXT PRIMARY KEY,document TEXT,party TEXT,kind TEXT,day TEXT,amount TEXT,origin TEXT)")
                db.executemany("INSERT INTO documents VALUES (?,?,?,?,?)",[(did,*values) for did,values in documents.items()])
                db.executemany("INSERT INTO events VALUES (?,?,?,?,?,?,?)",[(eid,*values) for eid,values in events.items()])
                db.create_aggregate("exact_sum",1,ExactSum)
                db.execute("PRAGMA query_only=ON")
                matches=db.execute("SELECT party,issued,due,gross FROM documents WHERE id=? AND party=? AND issued<=?",(query.document_id,query.party_id,query.as_of)).fetchall()
                totals={kind:(Decimal(amount),count) for kind,amount,count in db.execute("SELECT kind,exact_sum(amount),COUNT(*) FROM events WHERE document=? AND day<=? GROUP BY kind ORDER BY kind",(query.document_id,query.as_of))}
        else:
            matches=[values for did,values in documents.items() if did==query.document_id and values[0]==query.party_id and values[1]<=query.as_of]
            totals={}
            for did,_,kind,effective,amount,_ in events.values():
                if did!=query.document_id or effective>query.as_of:continue
                previous,count=totals.get(kind,(Fraction(0),0));totals[kind]=(previous+Fraction(amount),count+1)
        if len(matches)!=1:raise ValueError("exact original document/party absent at requested as-of")
        party,issued,due,gross=matches[0]
        paid=totals.get("payment",(number(0),0))[0]
        credit=totals.get("credit_note",(number(0),0))[0]
        refund=totals.get("refund",(number(0),0))[0]
        net_paid=paid-refund
        balance=number(gross)-credit-net_paid
        due_amount=max(number(0),balance);credit_balance=max(number(0),-balance)
        if net_paid<0 or credit>number(gross) or balance!=due_amount-credit_balance:
            raise ArithmeticError("settlement conservation violated")
        return {"rows":[{"mode":"document_settlement","side":query.side,"document_id":query.document_id,"party_id":party,
            "issued":issued,"due":due,"as_of":query.as_of,"history_through":query.history_through,"currency":query.currency,"minor_units":query.minor_units,
            "gross_minor":gross,"credit_note_minor":str(int(credit)),"payment_minor":str(int(paid)),"refund_minor":str(int(refund)),
            "net_paid_minor":str(int(net_paid)),"amount_minor":str(int(balance)),"due_minor":str(int(due_amount)),"credit_balance_minor":str(int(credit_balance)),
            "credit_direction":("organization_owes_customer" if query.side=="receivables" else "supplier_owes_organization") if credit_balance else "none",
            "status":"open" if balance>0 else "credit_balance" if balance<0 else "closed","selected_event_count":sum(count for _,count in totals.values()),
            "settlement_source_id":"upload-"+query.settlement_file_id,"settlement_source_version":query.settlement_version,
            "basis":query.balance_policy,"source_scope":"owner_confirmed_linked_history_read_only_no_tax_fx_or_cash_execution"}],"missing_fields":[]}


def _party_settlement_observation(documents,events,query,*,readback,ledger_observation=None):
    """Bounded pure grouping; positive dues and document credits never offset."""
    from decimal import localcontext
    with localcontext() as context:
        context.prec=80
        number=Decimal if readback else Fraction
        if readback:
            class ExactSum:
                def __init__(self):self.total=Decimal(0)
                def step(self,value):self.total+=Decimal(value)
                def finalize(self):return str(self.total)
            with sqlite3.connect(":memory:") as db:
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("CREATE TABLE documents (id TEXT PRIMARY KEY,party TEXT,issued TEXT,due TEXT,gross TEXT)")
                db.execute("CREATE TABLE events (id TEXT PRIMARY KEY,document TEXT,party TEXT,kind TEXT,day TEXT,amount TEXT,origin TEXT)")
                db.executemany("INSERT INTO documents VALUES (?,?,?,?,?)",[(did,*v) for did,v in documents.items()])
                db.executemany("INSERT INTO events VALUES (?,?,?,?,?,?,?)",[(eid,*v) for eid,v in events.items()])
                db.create_aggregate("exact_sum",1,ExactSum)
                db.execute("PRAGMA query_only=ON")
                selected=db.execute("SELECT id,party,gross FROM documents WHERE issued<=? AND (? IS NULL OR party=?) ORDER BY party,id",(query.as_of,query.party_id,query.party_id)).fetchall()
                totals={(did,kind):(Decimal(amount),count) for did,kind,amount,count in db.execute("SELECT e.document,e.kind,exact_sum(e.amount),COUNT(*) FROM events e JOIN documents d ON d.id=e.document WHERE d.issued<=? AND e.day<=? AND (? IS NULL OR d.party=?) GROUP BY e.document,e.kind",(query.as_of,query.as_of,query.party_id,query.party_id))}
        else:
            selected=[(did,party,gross) for did,(party,issued,_,gross) in documents.items() if issued<=query.as_of and (query.party_id is None or party==query.party_id)]
            selected_ids={did for did,_,_ in selected};totals={}
            for did,_,kind,day,amount,_ in events.values():
                if did not in selected_ids or day>query.as_of:continue
                previous,count=totals.get((did,kind),(Fraction(0),0));totals[(did,kind)]=(previous+Fraction(amount),count+1)
        if not selected:raise ValueError("confirmed party documents absent at requested as-of; no invented zero")
        grouped={}
        for did,party,gross in selected:
            metrics=grouped.setdefault(party,{key:number(0) for key in ("gross","credit","payment","refund","balance","due","credit_balance","documents","open","credit_documents","closed","events")})
            paid,pc=totals.get((did,"payment"),(number(0),0));credit,cc=totals.get((did,"credit_note"),(number(0),0));refund,rc=totals.get((did,"refund"),(number(0),0))
            balance=number(gross)-credit-paid+refund
            if paid-refund<0 or credit>number(gross):raise ArithmeticError("document settlement invariant violated")
            for key,value in (("gross",number(gross)),("credit",credit),("payment",paid),("refund",refund),("balance",balance),
                              ("due",max(number(0),balance)),("credit_balance",max(number(0),-balance)),("documents",1),
                              ("open",int(balance>0)),("credit_documents",int(balance<0)),("closed",int(balance==0)),("events",pc+cc+rc)):
                metrics[key]+=value
        if query.view=="control":
            if not ledger_observation or len(ledger_observation.get("rows",[]))!=1:
                raise ValueError("exact confirmed control-account observation required")
            source=ledger_observation["rows"][0]
            raw=source.get("amount_minor")
            if (source.get("mode")!="account_balance" or source.get("account")!=query.control_account
                    or source.get("as_of")!=query.as_of or source.get("currency")!=query.currency or source.get("minor_units")!=query.minor_units
                    or not isinstance(raw,str) or not re.fullmatch(r"-?[0-9]{1,28}",raw)):
                raise ValueError("control-account observation scope mismatch")
            aggregate={key:sum((m[key] for m in grouped.values()),number(0)) for key in ("balance","due","credit_balance","documents")}
            if aggregate["balance"]!=aggregate["due"]-aggregate["credit_balance"]:raise ArithmeticError("control subledger conservation violated")
            signed=number(raw) if query.side=="receivables" else -number(raw)
            gap=signed-aggregate["balance"]
            return {"rows":[{"mode":"control_account_gap","side":query.side,"as_of":query.as_of,"history_through":query.history_through,
                "currency":query.currency,"minor_units":query.minor_units,"control_account":query.control_account,
                "control_debit_minus_credit_minor":raw,"control_normalization":"debit_minus_credit" if query.side=="receivables" else "credit_minus_debit",
                "control_balance_minor":str(int(signed)),"subledger_balance_minor":str(int(aggregate["balance"])),
                "subledger_due_minor":str(int(aggregate["due"])),"subledger_credit_balance_minor":str(int(aggregate["credit_balance"])),
                "amount_minor":str(int(gap)),"gap_minor":str(int(gap)),"status":"matched" if gap==0 else "mismatch",
                "party_count":len(grouped),"document_count":int(aggregate["documents"]),
                "ledger_source_id":"upload-"+query.ledger_file_id,"ledger_source_version":query.ledger_version,
                "settlement_source_id":"upload-"+query.settlement_file_id,"settlement_source_version":query.settlement_version,
                "basis":"normalized_control_balance_minus_signed_subledger","netting_policy":"due_and_credit_totals_disclosed_no_offset_or_posting",
                "source_scope":"owner_confirmed_three_source_comparison_no_inferred_cause_or_legal_assurance"}],"missing_fields":[]}
        if query.order_by=="party_id":parties=sorted(grouped)
        else:
            metric={"due_desc":"due","net_desc":"balance","credit_desc":"credit_balance"}[query.order_by]
            parties=sorted(grouped,key=lambda party:(-grouped[party][metric],party))
        matched=len(parties)
        if query.top_n is None and matched>25:raise ValueError("party report exceeds25; explicit monetary Top-N required,never silently truncated")
        returned=parties if query.top_n is None else parties[:query.top_n]
        rows=[]
        for rank,party in enumerate(returned,1):
            m=grouped[party]
            if (m["balance"]!=m["due"]-m["credit_balance"]
                    or m["gross"]-m["credit"]-m["payment"]+m["refund"]!=m["balance"]
                    or m["documents"]!=m["open"]+m["credit_documents"]+m["closed"]):
                raise ArithmeticError("party conservation violated")
            status=("mixed_due_and_credit" if m["due"] and m["credit_balance"] else "open" if m["due"] else "credit_balance" if m["credit_balance"] else "closed")
            rows.append({"mode":"party_settlement","view":query.view,"side":query.side,"party_id":party,"as_of":query.as_of,
                "history_through":query.history_through,"currency":query.currency,"minor_units":query.minor_units,
                "gross_minor":str(int(m["gross"])),"credit_note_minor":str(int(m["credit"])),"payment_minor":str(int(m["payment"])),
                "refund_minor":str(int(m["refund"])),"net_paid_minor":str(int(m["payment"]-m["refund"])),"amount_minor":str(int(m["balance"])),
                "due_minor":str(int(m["due"])),"credit_balance_minor":str(int(m["credit_balance"])),
                "credit_direction":("organization_owes_customer" if query.side=="receivables" else "supplier_owes_organization") if m["credit_balance"] else "none",
                "status":status,"document_count":int(m["documents"]),"open_document_count":int(m["open"]),"credit_document_count":int(m["credit_documents"]),
                "closed_document_count":int(m["closed"]),"selected_event_count":int(m["events"]),"order_by":query.order_by,"rank":rank,
                "matched_party_count":matched,"returned_party_count":len(returned),"omitted_party_count":matched-len(returned),
                "netting_policy":"per_document_due_and_credit_kept_separate_no_offset_or_posting",
                "settlement_source_id":"upload-"+query.settlement_file_id,"settlement_source_version":query.settlement_version,
                "basis":query.balance_policy,"source_scope":"owner_confirmed_complete_party_history_read_only_no_tax_fx_or_cash_execution"})
        return {"rows":rows,"missing_fields":[]}


class PaymentAllocationQuery(BaseModel):
    """Confirmed unreversed cash-payment registry minus dated document allocations."""
    model_config = ConfigDict(extra="forbid",frozen=True)
    operation: Literal["finance.unallocated-payments"]
    side: Literal["receivables","payables"]
    party_id: str | None = Field(default=None,min_length=1,max_length=128)
    as_of: str = Field(min_length=10,max_length=10)
    history_through: str = Field(min_length=10,max_length=10)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    minor_units: int = Field(ge=0,le=6,strict=True)
    amount_basis: Literal["settled_payment_gross_before_allocations"]
    allocation_basis: Literal["dated_confirmed_document_allocations"]
    reversal_policy: Literal["confirmed_no_refunds_or_chargebacks_in_scope"]
    coverage_complete: bool = Field(strict=True)
    allocation_coverage_complete: bool = Field(strict=True)
    mapping: dict[Literal["payment_id","party_id","effective","amount","currency","status","direction"],str]
    allocation_mapping: dict[Literal["allocation_id","payment_id","document_id","party_id","effective","amount","currency"],str]
    allocation_file_id: str = Field(min_length=1,max_length=64)
    allocation_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    allocation_version: str = Field(pattern=r"^[a-f0-9]{64}$")
    delimiter: Literal[",",";","\t","|"] = ","
    data_format: Literal["delimited","json","xls","xlsx","sqlite","sql"] = "delimited"
    sheet: str | None = Field(default=None,max_length=100)
    allocation_delimiter: Literal[",",";","\t","|"] = ","
    allocation_data_format: Literal["delimited","json","xls","xlsx","sqlite","sql"] = "delimited"
    allocation_sheet: str | None = Field(default=None,max_length=100)

    @model_validator(mode="after")
    def explicit_registry_contract(self):
        if (date.fromisoformat(self.as_of).isoformat()!=self.as_of or date.fromisoformat(self.history_through).isoformat()!=self.history_through
                or self.as_of>self.history_through or not self.coverage_complete or not self.allocation_coverage_complete
                or self.party_id is not None and self.party_id!=self.party_id.strip()):
            raise ValueError("explicit complete payment/allocation history through as-of required")
        for mapping,keys in ((self.mapping,{"payment_id","party_id","effective","amount","currency","status","direction"}),
                (self.allocation_mapping,{"allocation_id","payment_id","document_id","party_id","effective","amount","currency"})):
            if set(mapping)!=keys or len(set(mapping.values()))!=len(keys) or any(not 1<=len(v)<=100 for v in mapping.values()):
                raise ValueError("distinct confirmed payment registry and dated allocation columns required")
        return self


def analyze_payment_allocation(raw,allocation_raw,query,*,readback=False):
    """R4 finops._matching unallocated math with explicit historical allocation dates."""
    from decimal import localcontext
    with localcontext() as context:
        context.prec=80
        number=Decimal if readback else Fraction
        def identifier(value):
            if not value or value!=value.strip() or len(value)>128:raise ValueError("bounded explicit source ID required")
            return value
        def calendar_day(value):
            parsed=date.fromisoformat(value)
            if parsed.isoformat()!=value or value>query.history_through:raise ValueError("source date must fit declared canonical history")
            return value
        def minor(value):
            value=value.translate(_DIGITS)
            if not re.fullmatch(r"[0-9]{1,16}(?:\.[0-9]{1,6})?",value):raise ValueError("positive gross payment/allocation amount required")
            scaled=number(value)*10**query.minor_units
            if scaled<=0 or scaled!=int(scaled):raise ValueError("positive exact minor units required; no implicit rounding")
            return str(int(scaled))
        payments={};direction="received" if query.side=="receivables" else "paid"
        for row in _reference_rows(raw,query):
            pid,party=identifier(row["payment_id"]),identifier(row["party_id"])
            day=calendar_day(row["effective"])
            if pid in payments or row["currency"]!=query.currency or row["status"]!="settled" or row["direction"]!=direction:
                raise ValueError("unique single-currency confirmed settled payments in declared direction required")
            payments[pid]=(party,day,minor(row["amount"]))
        if not payments:raise ValueError("payment registry absent; zero is not inferred")
        allocations=[];seen=set();allocated=defaultdict(int)
        for row in _reference_rows(allocation_raw,query,allocations=True):
            aid,pid,party,doc=(identifier(row[key]) for key in ("allocation_id","payment_id","party_id","document_id"))
            day=calendar_day(row["effective"])
            if (aid in seen or pid not in payments or party!=payments[pid][0] or row["currency"]!=query.currency or day<payments[pid][1]):
                raise ValueError("duplicate/orphan/cross-party/currency/date-invalid allocation")
            seen.add(aid);amount=minor(row["amount"]);allocated[pid]+=int(amount)
            if allocated[pid]>int(payments[pid][2]):raise ValueError("allocations exceed original registered payment")
            allocations.append((aid,pid,doc,party,day,amount))
        if readback:
            with sqlite3.connect(":memory:") as db:
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("CREATE TABLE payments (id TEXT PRIMARY KEY,party TEXT,day TEXT,amount TEXT)")
                db.execute("CREATE TABLE allocations (id TEXT PRIMARY KEY,payment TEXT,document TEXT,party TEXT,day TEXT,amount TEXT)")
                db.executemany("INSERT INTO payments VALUES (?,?,?,?)",[(pid,*v) for pid,v in payments.items()])
                db.executemany("INSERT INTO allocations VALUES (?,?,?,?,?,?)",allocations)
                db.execute("PRAGMA query_only=ON")
                rows=db.execute("SELECT p.id,p.amount,a.amount FROM payments p LEFT JOIN allocations a ON a.payment=p.id AND a.day<=? WHERE p.day<=? AND (? IS NULL OR p.party=?) ORDER BY p.id,a.id",(query.as_of,query.as_of,query.party_id,query.party_id)).fetchall()
            selected={};counts=0
            for pid,total,amount in rows:
                if pid not in selected:selected[pid]=[Decimal(total),Decimal(0)]
                if amount is not None:selected[pid][1]+=Decimal(amount);counts+=1
        else:
            selected={pid:[Fraction(amount),Fraction(0)] for pid,(party,day,amount) in payments.items() if day<=query.as_of and (query.party_id is None or party==query.party_id)}
            counts=0
            for _,pid,_,_,day,amount in allocations:
                if pid in selected and day<=query.as_of:selected[pid][1]+=Fraction(amount);counts+=1
        if not selected:raise ValueError("no registered payments in confirmed party/as-of scope; no invented zero")
        if any(used>total for total,used in selected.values()):raise ArithmeticError("historical allocation conservation violated")
        gross=sum((v[0] for v in selected.values()),number(0));used=sum((v[1] for v in selected.values()),number(0));unallocated=gross-used
        return {"rows":[{"mode":"unallocated_payments","side":query.side,"direction":direction,**({"party_id":query.party_id} if query.party_id is not None else {}),
            "party_scope":"all_confirmed_parties" if query.party_id is None else "exact_party","as_of":query.as_of,"history_through":query.history_through,
            "currency":query.currency,"minor_units":query.minor_units,"gross_payment_minor":str(int(gross)),"allocated_minor":str(int(used)),"amount_minor":str(int(unallocated)),
            "payment_count":len(selected),"unallocated_payment_count":sum(total>amount for total,amount in selected.values()),
            "fully_allocated_payment_count":sum(total==amount for total,amount in selected.values()),"selected_allocation_count":counts,
            "allocation_source_id":"upload-"+query.allocation_file_id,"allocation_source_version":query.allocation_version,
            "basis":"registered_settled_payments_minus_dated_allocations_on_or_before_as_of","reversal_policy":query.reversal_policy,
            "status":"unallocated_remaining" if unallocated else "fully_allocated",
            "source_scope":"owner_confirmed_unreversed_registry_and_allocations_not_document_or_bank_authenticity"}],"missing_fields":[]}


class ProjectBudgetQuery(BaseModel):
    """Owner-confirmed cumulative project snapshot, not inferred monthly GL."""
    model_config = ConfigDict(extra="forbid",frozen=True)
    operation: Literal["finance.project-budget"]
    project_id: str = Field(min_length=1,max_length=128)
    as_of: str = Field(min_length=10,max_length=10)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    minor_units: int = Field(ge=0,le=6,strict=True)
    amount_basis: Literal["approved_budget_and_booked_cost_same_basis"]
    coverage_complete: bool = Field(strict=True)
    mapping: dict[Literal["project_id","as_of","budget","spent","currency"],str]
    delimiter: Literal[",",";","\t","|"] = ","
    data_format: Literal["delimited","json","xls","xlsx","sqlite","sql"] = "delimited"
    sheet: str | None = Field(default=None,max_length=100)

    @model_validator(mode="after")
    def explicit_project_snapshot(self):
        if (self.project_id!=self.project_id.strip() or date.fromisoformat(self.as_of).isoformat()!=self.as_of
                or not self.coverage_complete or set(self.mapping)!={"project_id","as_of","budget","spent","currency"}
                or len(set(self.mapping.values()))!=5 or any(not 1<=len(v)<=100 for v in self.mapping.values())):
            raise ValueError("exact project/date and complete same-basis snapshot columns required")
        return self


def analyze_project_budget(raw,query,*,readback=False):
    """R4 finops._projects budget-spent and spent/budget, exact snapshot only."""
    from decimal import localcontext,ROUND_HALF_UP
    with localcontext() as context:
        context.prec=80
        number=Decimal if readback else Fraction
        entries=[];seen=set()
        for row in _reference_rows(raw,query):
            project,day,currency=(row[k] for k in ("project_id","as_of","currency"))
            if (not project or project!=project.strip() or len(project)>128
                    or date.fromisoformat(day).isoformat()!=day or not re.fullmatch(r"[A-Z]{3}",currency)
                    or (project,day) in seen):
                raise ValueError("unique canonical project/date snapshot required")
            seen.add((project,day));amounts=[]
            for field in ("budget","spent"):
                value=row[field].translate(_DIGITS)
                if not re.fullmatch(r"[0-9]{1,16}(?:\.[0-9]{1,6})?",value):
                    raise ValueError("finite nonnegative project source amounts required")
                scaled=number(value)*10**query.minor_units
                if scaled!=int(scaled) or field=="budget" and scaled<=0:
                    raise ValueError("positive budget and exact source minor units required;no implicit rounding")
                amounts.append(str(int(scaled)))
            entries.append((project,day,currency,*amounts))
        if readback:
            with sqlite3.connect(":memory:") as db:
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("CREATE TABLE projects (project TEXT,day TEXT,currency TEXT,budget TEXT,spent TEXT,PRIMARY KEY(project,day))")
                db.executemany("INSERT INTO projects VALUES (?,?,?,?,?)",entries)
                db.execute("PRAGMA query_only=ON")
                selected=db.execute("SELECT budget,spent,currency FROM projects WHERE project=? AND day=?",(query.project_id,query.as_of)).fetchmany(2)
        else:
            selected=[(budget,spent,currency) for project,day,currency,budget,spent in entries if project==query.project_id and day==query.as_of]
        if len(selected)!=1 or selected[0][2]!=query.currency:
            raise ValueError("exact project/date/currency snapshot missing;no invented zero or latest fallback")
        budget,spent=(number(v) for v in selected[0][:2]);remaining=budget-spent
        # Convert the independently measured Decimal numerator/denominator to an
        # exact ratio only after lookup; never round a repeating percentage.
        ratio=Fraction(spent*100)/Fraction(budget)
        shown=(Decimal(ratio.numerator)/Decimal(ratio.denominator)).quantize(Decimal("0.000000000001"),rounding=ROUND_HALF_UP)
        if abs(Fraction(shown)-ratio)>Fraction(1,2*10**12):raise ArithmeticError("project display precision violated")
        return {"rows":[{"mode":"project_budget_snapshot","project_id":query.project_id,"as_of":query.as_of,
            "currency":query.currency,"minor_units":query.minor_units,"budget_minor":str(int(budget)),"spent_minor":str(int(spent)),
            "amount_minor":str(int(remaining)),"remaining_minor":str(int(remaining)),"utilisation_percent_exact":str(ratio),
            "utilisation_percent_approximation":format(shown,"f"),"approximation_decimal_places":12,"display_rounding":"half_up_only_not_source_rounding",
            "status":"overrun" if remaining<0 else "exhausted" if remaining==0 else "available",
            "amount_basis":query.amount_basis,"source_scope":"owner_confirmed_project_snapshot_not_ledger_bank_or_forecast_assurance"}],"missing_fields":[]}


class PayrollReconciliationQuery(BaseModel):
    """Completed-run dates versus GL posting dates; no inferred payroll accrual."""
    model_config=ConfigDict(extra="forbid",frozen=True)
    operation: Literal["finance.payroll-reconciliation"]
    period_start: str = Field(min_length=10,max_length=10)
    as_of: str = Field(min_length=10,max_length=10)
    payroll_account: str = Field(min_length=1,max_length=128)
    expense_category: str = Field(min_length=1,max_length=128)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    minor_units: int = Field(ge=0,le=6,strict=True)
    completed_status_value: str = Field(min_length=1,max_length=128)
    amount_basis: Literal["completed_run_dates_and_gl_posting_dates_same_window"]
    coverage_complete: bool = Field(strict=True)
    mapping: dict[Literal["run_id","run_at","status","total","currency"],str]
    ledger_file_id: str = Field(min_length=1,max_length=64)
    ledger_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    ledger_version: str = Field(pattern=r"^[a-f0-9]{64}$")
    delimiter: Literal[",",";","\t","|"] = ","
    data_format: Literal["delimited","json","xls","xlsx","sqlite","sql"] = "delimited"
    sheet: str | None = Field(default=None,max_length=100)

    @model_validator(mode="after")
    def explicit_payroll_sources(self):
        start,end=date.fromisoformat(self.period_start),date.fromisoformat(self.as_of)
        if (start.isoformat()!=self.period_start or end.isoformat()!=self.as_of
                or not 0<=(end-start).days<=366 or not self.coverage_complete
                or any(v!=v.strip() for v in (self.payroll_account,self.expense_category,self.completed_status_value))
                or set(self.mapping)!={"run_id","run_at","status","total","currency"}
                or len(set(self.mapping.values()))!=5
                or any(not 1<=len(v)<=100 or v!=v.strip() for v in self.mapping.values())):
            raise ValueError("explicit bounded run-date window,account,status and complete distinct source roles required")
        return self


def analyze_payroll_reconciliation(raw,query,*,readback=False,ledger_observation=None):
    """R4 finerP._payroll_cost/finrecon.payroll_gap_note, without cause inference.

    The independently read GL expense remains amount_minor. A nonzero run-minus-
    GL gap reports disagreement only; neither source establishes posting cause.
    """
    if (not ledger_observation or ledger_observation.get("missing_fields")!=[]
            or len(ledger_observation.get("rows",[]))!=1):
        raise ValueError("complete confirmed payroll expense-account observation required")
    ledger=ledger_observation["rows"][0]
    if (ledger.get("mode")!="expense_account_total" or ledger.get("account")!=query.payroll_account
            or ledger.get("category")!=query.expense_category or ledger.get("period_start")!=query.period_start
            or ledger.get("as_of")!=query.as_of or ledger.get("currency")!=query.currency
            or ledger.get("minor_units")!=query.minor_units or ledger.get("status")!="computed"
            or ledger.get("basis")!="debit_minus_credit"
            or not isinstance(ledger.get("category_rows"),int) or isinstance(ledger.get("category_rows"),bool)
            or ledger["category_rows"]<1):
        raise ValueError("payroll expense-account/date/category/currency/scale mismatch")
    gl=ledger.get("amount_minor")
    if not isinstance(gl,str) or not re.fullmatch(r"-?(?:0|[1-9][0-9]{0,28})",gl):
        raise ValueError("exact signed GL minor amount required")
    with localcontext() as context:
        context.prec=80
        entries=[];seen=set()
        for row in _reference_rows(raw,query):
            rid,day,status,currency=(row[k] for k in ("run_id","run_at","status","currency"))
            if (not rid or rid!=rid.strip() or len(rid)>128 or rid in seen
                    or date.fromisoformat(day).isoformat()!=day
                    or not status or status!=status.strip() or len(status)>128
                    or not re.fullmatch(r"[A-Z]{3}",currency)):
                raise ValueError("unique canonical payroll run/date/status/currency required")
            seen.add(rid)
            value=row["total"].translate(_DIGITS)
            if not re.fullmatch(r"[0-9]{1,16}(?:\.[0-9]{1,6})?",value):
                raise ValueError("finite nonnegative source payroll total required")
            exact=Fraction(value)*10**query.minor_units
            decimal=Decimal(value)*10**query.minor_units
            if exact.denominator!=1 or Fraction(decimal)!=exact:
                raise ValueError("exact payroll minor units required;no implicit source rounding")
            entries.append((rid,day,status,currency,str(int(decimal if readback else exact))))
        if readback:
            class ExactSum:
                def __init__(self):self.total=Decimal(0)
                def step(self,value):self.total+=Decimal(value)
                def finalize(self):return str(self.total)
            with sqlite3.connect(":memory:") as db:
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("CREATE TABLE payroll (id TEXT PRIMARY KEY,day TEXT,status TEXT,currency TEXT,total TEXT)")
                db.executemany("INSERT INTO payroll VALUES (?,?,?,?,?)",entries)
                db.create_aggregate("exact_sum",1,ExactSum)
                db.execute("PRAGMA query_only=ON")
                params=(query.period_start,query.as_of,query.currency,query.completed_status_value)
                count,total=db.execute("SELECT COUNT(*),exact_sum(total) FROM payroll WHERE day BETWEEN ? AND ? AND currency=? AND status=?",params).fetchone()
                window_count=db.execute("SELECT COUNT(*) FROM payroll WHERE day BETWEEN ? AND ? AND currency=?",params[:3]).fetchone()[0]
            run_total=Decimal(total) if total is not None else Decimal(0)
            gap=run_total-Decimal(gl)
        else:
            window=[r for r in entries if query.period_start<=r[1]<=query.as_of and r[3]==query.currency]
            selected=[r for r in window if r[2]==query.completed_status_value]
            count,window_count=len(selected),len(window)
            run_total=sum((Fraction(r[4]) for r in selected),Fraction())
            gap=run_total-Fraction(gl)
        if not count:
            raise ValueError("no completed payroll runs in explicit date/currency scope;no invented zero or GL substitution")
        if Fraction(gap)!=Fraction(run_total)-Fraction(gl) or Fraction(Decimal(str(int(gap))))!=Fraction(gap):
            raise ArithmeticError("payroll gap exact conservation failed")
        return {"rows":[{"mode":"payroll_reconciliation","amount_minor":gl,"gl_expense_minor":gl,
            "completed_run_total_minor":str(int(run_total)),"difference_minor":str(int(gap)),
            "difference_basis":"completed_run_total_minus_gl_expense","basis":"gl_expense_debit_minus_credit_retained",
            "period_start":query.period_start,"as_of":query.as_of,"currency":query.currency,"minor_units":query.minor_units,
            "payroll_account":query.payroll_account,"expense_category":query.expense_category,
            "completed_status_value":query.completed_status_value,"completed_run_count":count,
            "excluded_noncompleted_in_window_count":window_count-count,"source_run_count":len(entries),
            "excluded_outside_date_currency_scope_count":len(entries)-window_count,
            "ledger_category_rows":ledger["category_rows"],"ledger_source_id":"upload-"+query.ledger_file_id,
            "ledger_source_version":query.ledger_version,"amount_basis":query.amount_basis,
            "status":"matched" if gap==0 else "mismatch",
            "source_scope":"owner_confirmed_run_and_posting_dates_not_accrual_tax_employee_hours_or_posting_cause_assurance"}],"missing_fields":[]}


class AssetSnapshotQuery(BaseModel):
    """Recorded cost/NBV snapshot,not a forecast or statutory depreciation policy."""
    model_config=ConfigDict(extra="forbid",frozen=True)
    operation: Literal["finance.asset-snapshot"]
    as_of: str = Field(min_length=10,max_length=10)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    minor_units: int = Field(ge=0,le=6,strict=True)
    category_value: str | None = Field(default=None,min_length=1,max_length=128)
    amount_basis: Literal["recorded_acquisition_cost_and_net_book_value_same_snapshot"]
    coverage_complete: bool = Field(strict=True)
    mapping: dict[Literal["asset_id","as_of","category","cost","nbv","currency"],str]
    delimiter: Literal[",",";","\t","|"]=","
    data_format: Literal["delimited","json","xls","xlsx","sqlite","sql"]="delimited"
    sheet: str | None = Field(default=None,max_length=100)
    @model_validator(mode="after")
    def explicit_snapshot(self):
        if (date.fromisoformat(self.as_of).isoformat()!=self.as_of or not self.coverage_complete
                or self.category_value is not None and self.category_value!=self.category_value.strip()
                or set(self.mapping)!={"asset_id","as_of","category","cost","nbv","currency"}
                or len(set(self.mapping.values()))!=6 or any(not 1<=len(v)<=100 for v in self.mapping.values())):
            raise ValueError("complete exact-date asset snapshot and distinct confirmed roles required")
        return self


def analyze_asset_snapshot(raw,query,*,readback=False):
    from decimal import localcontext
    with localcontext() as context:
        context.prec=80;number=Decimal if readback else Fraction
        entries=[];seen=set()
        for row in _reference_rows(raw,query):
            aid,day,category,currency=(row[k] for k in ("asset_id","as_of","category","currency"))
            if (not aid or aid!=aid.strip() or len(aid)>128 or not category or category!=category.strip() or len(category)>128
                    or date.fromisoformat(day).isoformat()!=day or not re.fullmatch(r"[A-Z]{3}",currency) or (aid,day) in seen):
                raise ValueError("unique canonical asset/date/category/currency required")
            seen.add((aid,day));amounts=[]
            for field in ("cost","nbv"):
                value=row[field].translate(_DIGITS)
                if not re.fullmatch(r"[0-9]{1,16}(?:\.[0-9]{1,6})?",value):raise ValueError("finite nonnegative source asset amounts required")
                amount=number(value)*10**query.minor_units
                if amount!=int(amount):raise ValueError("exact asset minor units required;no implicit rounding")
                amounts.append(str(int(amount)))
            if int(amounts[1])>int(amounts[0]):raise ValueError("recorded NBV exceeds cost;this bounded snapshot contract does not infer revaluation")
            entries.append((aid,day,category,currency,*amounts))
        if readback:
            with sqlite3.connect(":memory:") as db:
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("CREATE TABLE assets (id TEXT,day TEXT,category TEXT,currency TEXT,cost TEXT,nbv TEXT,PRIMARY KEY(id,day))")
                db.executemany("INSERT INTO assets VALUES (?,?,?,?,?,?)",entries);db.execute("PRAGMA query_only=ON")
                selected=db.execute("SELECT cost,nbv FROM assets WHERE day=? AND currency=? AND (? IS NULL OR category=?)",(query.as_of,query.currency,query.category_value,query.category_value)).fetchall()
        else:selected=[(cost,nbv) for _,day,category,currency,cost,nbv in entries if day==query.as_of and currency==query.currency and (query.category_value is None or category==query.category_value)]
        if not selected:raise ValueError("exact asset snapshot/category missing;no invented0 or latest fallback")
        cost=sum((number(v[0]) for v in selected),number(0));nbv=sum((number(v[1]) for v in selected),number(0))
        common={"mode":"asset_snapshot","as_of":query.as_of,"currency":query.currency,"minor_units":query.minor_units,"asset_count":len(selected),
                "category_scope":"all_confirmed_categories" if query.category_value is None else "exact_category",
                **({"category":query.category_value} if query.category_value is not None else {}),"amount_basis":query.amount_basis,
                "source_scope":"owner_confirmed_recorded_asset_snapshot_not_legal_depreciation_or_valuation_assurance","status":"computed"}
        return {"rows":[{**common,"component":name,"amount_minor":str(int(value)),"basis":basis} for name,value,basis in (
            ("acquisition_cost",cost,"sum_recorded_acquisition_cost"),("net_book_value",nbv,"sum_recorded_net_book_value"),
            ("accumulated_depreciation",cost-nbv,"recorded_cost_minus_recorded_nbv_no_revaluation_inference"))],"missing_fields":[]}
