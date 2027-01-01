"""Stateless result-writing capability: evidence decides facts; code writes prose.

No model, tool execution or memory write occurs here. Arbitrary generated prose
cannot acquire truth through this formatter. Reuse the native Brain/journal.
"""

from __future__ import annotations

import hashlib
import json
import re
from decimal import ROUND_HALF_UP, Decimal, localcontext
from typing import TYPE_CHECKING, Literal

from app.youtab_chat.code_first import calculate, calculation_provenance, isolated_user_history, match_calculation
from app.youtab_chat.result_formatting import _BUSINESS_COPY, _business_report
from pydantic import BaseModel, ConfigDict, Field, model_serializer

if TYPE_CHECKING:
    from app.brain.contracts import BrainRequest, BrainResult, BrainTrace

Language = Literal["en", "nl", "fa"]


def _display_localize(text: str, language: Language) -> str:
    """Adapt R4 display.to_fa only for proved numeric display strings, never IDs."""
    if language == "fa":
        text = re.sub(r"(?<=\d)\.(?=\d)", "\u066b", text)
        text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "\u066c", text)
        return text.translate(str.maketrans("0123456789%", "۰۱۲۳۴۵۶۷۸۹٪"))
    if language == "nl":
        return text.translate(str.maketrans({".": ",", ",": "."}))
    return text


def _display_number(value: str, language: Language, *, kind: str = "number", currency: str | None = None) -> str:
    """R4 display format_number/_quantized, with rounding explicitly disclosed.

    Called only on known numeric facts. The original verified value and units
    never change, and display strings never feed calculation or verification.
    """
    if len(value) > 96 or not re.fullmatch(r"-?\d+(?:\.\d+)?", value, re.ASCII):
        raise ValueError("display_numeric_fact_required")
    if kind not in {"number", "money", "percent", "count"}:
        raise ValueError("display_kind_unsupported")
    number = Decimal(value)
    with localcontext() as context:
        context.prec = 200
        if kind == "count" and number != number.to_integral_value():
            raise ValueError("display_count_not_integral")
        if kind in {"money", "percent"}:
            rounded = number.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            rounded = abs(rounded) if rounded == 0 else rounded
            text = format(rounded, ",.2f" if kind == "money" else ".2f")
        else:
            rounded = number.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP) if number.as_tuple().exponent < -6 else number
            text = format(rounded, "f")
            if "." in text:
                text = text.rstrip("0").rstrip(".")
            if rounded == 0:
                text = "0"
        if kind == "percent":
            text += "%"
        if currency is not None:
            if kind != "money" or not re.fullmatch(r"[A-Z]{3}", currency):
                raise ValueError("display_currency_not_source_bound")
            text = currency + " " + text
        if rounded != number:
            text = "≈ " + text
    return _display_localize(text, language)


class ResultWritingOptions(BaseModel):
    """Presentation preferences only. A client cannot submit trusted facts."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    language: Language = "en"
    view: Literal["card", "table", "chart"] = "card"
    include_record_facts: bool = False
    export_formats: tuple[Literal["csv", "json", "xlsx", "pdf"], ...] = Field(default=(), max_length=4)
    chart_kind: Literal["auto", "bar", "line", "candlestick"] = "auto"


class RecordFacts(BaseModel):
    """Observed owned journal facts; not a proof of arbitrary business effects."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    scope: Literal["owned_durable_arithmetic_run"] = "owned_durable_arithmetic_run"
    source_ref: str = Field(pattern=r"^brain:[\w.-]{1,64}:ledger$")
    outcome: Literal["completed"] = "completed"
    event_count: int = Field(ge=3)
    recorded_engine_invocations: Literal[0, 1] = 0
    hash_chain_intact: Literal[True] = True
    structural_integrity: Literal[True] = True


class ResultViewRow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    key: Literal["left", "right", "result"]
    label: str = Field(min_length=1, max_length=80)
    value: str | None = Field(default=None, max_length=80, pattern=r"^-?\d+(?:\.\d+)?$")
    ratio: float = Field(ge=-1, le=1, allow_inf_nan=False)
    display: str | None = Field(default=None, max_length=160)


class ResultView(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    kind: Literal["card", "table", "chart"]
    title: str = Field(min_length=1, max_length=80)
    rows: tuple[ResultViewRow, ...] = Field(max_length=3)
    geometry: Literal["relative_magnitude_approximate"] = "relative_magnitude_approximate"
    values: Literal["exact_decimal_strings"] = "exact_decimal_strings"


class ResultExplanation(BaseModel):
    """Separate, additive projection; does not mutate BrainResult v1."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    kind: Literal["simorgh.result"] = "simorgh.result"
    schema_version: Literal["1.0", "1.1"] = "1.0"
    run_id: str = Field(min_length=1, max_length=64)
    request_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    language: Language
    lifecycle: Literal["completed", "degraded", "failed", "refused"]
    verification: Literal["verified", "not_proven"]
    decision_summary: str
    evidence_summary: str
    assurance_summary: str
    # A receipt is not a calibrated probability of interpreting the whole task.
    intent_probability: None = None
    writer_generation_attempts: Literal[0] = 0
    facts: dict[str, str] = Field(default_factory=dict)
    display_facts: dict[str, str] = Field(default_factory=dict)
    evidence_refs: tuple[str, ...] = ()
    failure_kind: str | None = None
    thread_id: str | None = None
    presentation: ResultView | None = None
    record_facts: RecordFacts | None = None
    business_report: dict | None = None

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        data = handler(self)
        if self.record_facts is None:
            data.pop("record_facts", None)
        if self.business_report is None:
            data.pop("business_report", None)
        return data


_COPY = {
    "en": {
        "decision": "The complete request matched an exact calculation, so code handled it without a model.",
        "evidence": "Result: {answer}. Decimal calculation was independently checked using Fraction and bound to the completed run.",
        "assurance": "The calculation is verified. A calibrated probability of interpreting the request has not been measured.",
        "unproven": "The run is {state}. Its task result has not been independently verified.",
        "no_evidence": "No admitted independent task proof is available for this result.",
        "unknown": "Confidence is not measured. Completion of a response alone is not proof that the task succeeded.",
    },
    "nl": {
        "decision": "De volledige vraag paste bij een exacte berekening. Daarom voerde code deze uit zonder een model.",
        "evidence": "Uitkomst: {answer}. De Decimal-berekening is onafhankelijk met Fraction gecontroleerd en gekoppeld aan de afgeronde uitvoering.",
        "assurance": "De berekening is geverifieerd. Een gekalibreerde kans op de juiste interpretatie van de vraag is niet gemeten.",
        "unproven": "De uitvoering heeft de status {state}. Het taakresultaat is niet onafhankelijk geverifieerd.",
        "no_evidence": "Er is geen toegelaten onafhankelijk taakbewijs beschikbaar voor dit resultaat.",
        "unknown": "De zekerheid is niet gemeten. Een afgerond antwoord bewijst op zichzelf geen geslaagde taak.",
    },
    "fa": {
        "decision": "کل درخواست با یک محاسبهٔ دقیق مطابقت داشت؛ بنابراین کد آن را بدون مدل انجام داد.",
        "evidence": "نتیجه: {answer}. محاسبهٔ Decimal به‌طور مستقل با Fraction بررسی و به اجرای پایان‌یافته متصل شد.",
        "assurance": "محاسبه تأیید شده است. احتمال کالیبره‌شدهٔ درک درست درخواست اندازه‌گیری نشده است.",
        "unproven": "وضعیت اجرا «{state}» است. نتیجهٔ کار به‌طور مستقل تأیید نشده است.",
        "no_evidence": "برای این نتیجه، شواهد مستقل و پذیرفته‌شدهٔ انجام کار موجود نیست.",
        "unknown": "اطمینان اندازه‌گیری نشده است. پایان پاسخ، به‌تنهایی اثبات موفقیت کار نیست.",
    },
}
_STATES = {
    "en": {
        "completed": "completed",
        "degraded": "degraded",
        "failed": "failed",
        "refused": "refused",
    },
    "nl": {
        "completed": "afgerond",
        "degraded": "verminderd",
        "failed": "mislukt",
        "refused": "geweigerd",
    },
    "fa": {
        "completed": "پایان‌یافته",
        "degraded": "کاهش‌یافته",
        "failed": "ناموفق",
        "refused": "ردشده",
    },
}


def write_result(
    *,
    request: BrainRequest,
    result: BrainResult,
    trace: BrainTrace,
    options: ResultWritingOptions,
    recorded_ledger=None,
) -> ResultExplanation:
    """Code-selected writer; source-bound math or explicit lack of proof.

    Called only with the parent-owned request/result/trace, never a user-supplied
    result envelope. A foreign trace is rejected even for an unproven summary.
    """
    from app.brain.contracts import BrainOutcome
    from app.brain.journal import (
        STEP_CODE_VERIFIED,
        STEP_ENGINE_INVOKED,
        STEP_ENGINE_SELECTED,
        STEP_RUN_CLOSED,
    )

    if trace.brain_run_id != result.brain_run_id:
        raise ValueError("result_trace_scope_mismatch")
    closed = [event for event in trace.events if event.step == STEP_RUN_CLOSED]
    if len(closed) != 1 or closed[0].detail.get("outcome") != result.outcome.value:
        raise ValueError("result_terminal_evidence_missing")
    digest = hashlib.sha256(request.utterance.encode()).hexdigest()
    copy = _COPY[options.language]
    explanation = {
        "run_id": result.brain_run_id,
        "request_sha256": digest,
        "language": options.language,
        "lifecycle": result.outcome.value,
        "verification": "not_proven",
        "decision_summary": copy["unproven"].format(
            state=_STATES[options.language][result.outcome.value]
        ),
        "evidence_summary": copy["no_evidence"],
        "assurance_summary": copy["unknown"],
        "failure_kind": result.failure_kind.value if result.failure_kind else None,
        "thread_id": request.thread_id,
    }
    proof = result.task_proof
    if proof is None:
        return ResultExplanation(**explanation)
    if proof.capability == "business.read":
        return _write_business_result(request, result, trace, options, explanation, closed[0])
    # Revalidate the complete task, result and immutable terminal proof. A
    # correct number for the wrong/partial task must not become verified prose.
    translated = proof.mode == "model_translated"
    if translated:
        from app.youtab_chat.code_first import verify_translated_program
        if proof.capability != "arithmetic.exact" or proof.verifier != "fraction_recomputation":
            raise ValueError("result_numeric_method_rejected")
        verified_answer = verify_translated_program(request.utterance, proof.translated_program or "")
        code_events = [e for e in trace.events if e.step == STEP_CODE_VERIFIED]
        if (len(code_events) != 1 or code_events[0].detail.get("mode") != "model_translated"
                or code_events[0].detail.get("generation_attempts") != 1
                or code_events[0].detail.get("program_sha256") != hashlib.sha256((proof.translated_program or "").encode()).hexdigest()
                or result.decision is None
                or sum(e.step == STEP_ENGINE_INVOKED for e in trace.events) != 1):
            raise ValueError("result_task_proof_rejected")
    else:
        verified_answer = calculate(request.utterance)
        if (proof.capability, proof.verifier) != calculation_provenance(request.utterance):
            raise ValueError("result_numeric_method_rejected")
        numeric_events = [e for e in trace.events if e.step == STEP_CODE_VERIFIED]
        if (len(numeric_events) != 1
                or numeric_events[0].detail.get("capability") != proof.capability
                or numeric_events[0].detail.get("verifier") != proof.verifier):
            raise ValueError("result_numeric_method_rejected")
    if (
        proof.brain_run_id != result.brain_run_id
        or proof.tenant_id != request.principal.tenant_id
        or proof.user_id != request.principal.user_id
        or proof.session_id != request.principal.session_id
        or proof.workspace_id
        != (request.memory_workspace.workspace_id if request.memory_workspace else None)
        or proof.request_sha256 != digest
        or proof.response_sha256 != hashlib.sha256(result.content.encode()).hexdigest()
        or closed[0].detail.get("task_proof") != proof.model_dump()
        or result.outcome is not BrainOutcome.COMPLETED
        or (not translated and result.decision is not None)
        or (not translated and any(e.step in (STEP_ENGINE_SELECTED, STEP_ENGINE_INVOKED) for e in trace.events))
        or not any(e.step == STEP_CODE_VERIFIED for e in trace.events)
        or verified_answer != result.content
        or (
            request.native_history
            and not isolated_user_history(
                request.native_history,
                request.utterance,
            )
        )
    ):
        raise ValueError("result_task_proof_rejected")
    matched = match_calculation(proof.translated_program if translated else request.utterance)
    if matched is None:
        raise ValueError("result_whole_request_rejected")
    left, operation, right = matched
    if operation == "irr":
        from app.youtab_chat.code_first import _irr_result
        certificate = _irr_result(json.loads(left))
        if certificate is None:
            raise ValueError("result_irr_certificate_unavailable")
        facts = {**certificate, "cash_flows": left, "result": result.content}
    elif operation == "fx":
        from app.youtab_chat.code_first import _chain
        fx = json.loads(left)
        last = _chain(fx["program"])[-1]
        facts = {"expression": fx["program"], "currency": fx["base"],
                 "foreign_currency": fx["foreign"], "side": fx["side"],
                 "foreign_amount": fx["amount"], "booked_base_per_foreign": fx["booked"],
                 "settled_base_per_foreign": fx["settled"], "result": result.content.split(" ", 1)[1]}
        if "exact" in last:
            facts.update(exact_fraction=last["exact"], approximation=last["value"])
    elif operation == "invoice":
        invoice = json.loads(left)
        facts = {"currency": invoice["currency"], "minor_units": str(invoice["minor_units"]),
                 "order": invoice["order"], "rounding": invoice["rounding"],
                 "result": result.content.split(" ", 1)[1]}
    elif operation == "loan":
        from app.youtab_chat.code_first import _loan_result
        data = json.loads(left)
        last = _loan_result(data)
        if last is None:
            raise ValueError("result_amortisation_unavailable")
        facts = {**data, "result": result.content.split(" ", 1)[1],
                 "method": "monthly_annuity_in_arrears", "rate_basis": "nominal_annual_divided_by_12",
                 "rounding_policy": "unrounded_model_no_fees"}
        if "exact" in last:
            facts.update(exact_fraction=last["exact"], approximation=last["value"])
    elif operation == "ddb":
        from app.youtab_chat.code_first import _ddb_result
        data = json.loads(left)
        last = _ddb_result(data)
        facts = {**data, "result": result.content, "method": "double_declining_balance"}
        if "exact" in last:
            facts.update(exact_fraction=last["exact"], approximation=last["value"])
    elif operation in ("evaluate", "chain", "rate"):
        facts = {"expression": left, "result": result.content.removesuffix("%") if operation == "rate" else result.content}
        if operation == "rate":
            facts["rate_unit"] = "percent"
        if operation in {"chain", "rate"}:
            from app.youtab_chat.code_first import _chain
            last = _chain(left)[-1]
            if "exact" in last:
                facts.update(exact_fraction=last["exact"], approximation=last["value"])
    else:
        facts = {"left": left, "operation": operation, "right": right, "result": result.content}
        if operation == "/":
            from fractions import Fraction

            from app.youtab_chat.code_first import _render
            approximate, exact = _render(Fraction(left) / Fraction(right))
            if exact:
                facts.update(exact_fraction=exact, approximation=approximate)
    explanation.update(
        verification="verified",
        decision_summary=copy["decision"],
        evidence_summary=copy["evidence"].format(answer=result.content),
        assurance_summary=copy["assurance"],
        facts=facts,
        evidence_refs=(
            f"brain:{result.brain_run_id}:code_verified",
            f"brain:{result.brain_run_id}:run_closed",
        ),
    )
    if translated:
        explanation["decision_summary"] = {
            "en": "The model proposed a translation; code independently aligned every arithmetic stage to the original request and verified the calculation.",
            "fa": "مدل ترجمه را پیشنهاد داد؛ کد تمام مراحل حسابی را با درخواست اصلی تطبیق داد و محاسبه را مستقل تأیید کرد.",
            "nl": "Het model stelde een vertaling voor; code toetste alle rekenstappen aan de oorspronkelijke vraag en verifieerde de berekening.",
        }[options.language]
    if operation == "irr":
        explanation.update({
            "decision_summary": {
                "en": "Code solved the periodic IRR; no model was invoked.",
                "fa": "کد نرخ بازده داخلی دوره‌ای را حل کرد؛ مدلی فراخوانی نشد.",
                "nl": "Code berekende de periodieke IRR zonder modelaanroep.",
            }[options.language],
            "evidence_summary": {
                "en": "The displayed rate has an independently checked exact NPV residual and sign-changing root interval.",
                "fa": "ماندهٔ NPV نرخ نمایش‌داده‌شده و بازهٔ محصورکنندهٔ ریشه به‌طور مستقل با حساب دقیق بررسی شدند.",
                "nl": "Het NPV-residu van het getoonde percentage en het tekenwisselende wortelinterval zijn onafhankelijk exact gecontroleerd.",
            }[options.language],
            "assurance_summary": {
                "en": "IRR is approximate, per cash-flow period, not automatically annual. Uniqueness applies only to admitted conventional cash flows.",
                "fa": "IRR تقریبی و برای هر دورهٔ جریان نقدی است؛ سالانه بودن فرض نشده است. یکتایی فقط برای جریان نقدی متعارف پذیرفته‌شده تأیید شده است.",
                "nl": "IRR is benaderd, per kasstroomperiode, niet automatisch per jaar. Uniciteit geldt alleen voor toegelaten conventionele kasstromen.",
            }[options.language],
        })
    if "exact_fraction" in facts:
        explanation["assurance_summary"] = {
            "en": "The fraction is exact; the decimal marked ≈ is a rounded approximation, not an exact decimal result.",
            "fa": "کسر دقیق است؛ عدد ده‌دهی با علامت ≈ یک تقریب گرد‌شده است و نتیجهٔ ده‌دهی دقیق محسوب نمی‌شود.",
            "nl": "De breuk is exact; het decimale getal met ≈ is een afgeronde benadering, geen exacte decimale uitkomst.",
        }[options.language]
    # Copy only known numeric facts into display; identifiers, expressions,
    # authoritative values, result bytes and export data remain unchanged.
    if "exact_fraction" in facts or operation == "irr":
        display_facts = {"result": _display_localize(result.content, options.language)}
    else:
        display_facts = {
            key: _display_number(value, options.language,
                                 kind=("money" if operation in {"invoice", "fx", "loan"} else "percent" if operation == "rate" else "number") if key == "result" else "number",
                                 currency=facts["currency"] if operation in {"invoice", "fx", "loan"} and key == "result" else None)
            for key, value in facts.items() if key in {"left", "right", "result"}
        }
    if operation == "invoice":
        display_facts.update({
            key: _display_number(invoice[key], options.language, kind="percent")
            for key in ("vat_percent", "discount_percent")
        })
    explanation["display_facts"] = display_facts
    output = ResultExplanation(**explanation)
    # View data comes only from verified numeric facts. Decimal labels remain
    # exact; ratios are explicitly approximate display geometry, not new facts.
    labels = {
        "en": ("Calculation", "First value", "Second value", "Result"),
        "nl": ("Berekening", "Eerste waarde", "Tweede waarde", "Uitkomst"),
        "fa": ("محاسبه", "مقدار اول", "مقدار دوم", "نتیجه"),
    }[options.language]
    if "exact_fraction" not in facts and operation != "irr":
        result_only = operation in ("evaluate", "invoice", "chain", "fx", "ddb", "rate", "loan")
        keys = ("result",) if result_only else ("left", "right", "result")
        values = [output.facts[key] for key in keys]
        row_labels = (labels[3],) if result_only else labels[1:]
        with localcontext() as context:
            context.prec = 80
            maximum = max(abs(Decimal(value)) for value in values)
            ratios = [float(Decimal(value) / maximum) if maximum else 0.0 for value in values]
        view = ResultView(
            kind=options.view,
            title=labels[0],
            rows=tuple(
                ResultViewRow(key=key, label=label, value=value, ratio=ratio,
                              display=output.display_facts[key])
                for key, label, value, ratio in zip(keys, row_labels, values, ratios, strict=True)
            ),
        )
        output = output.model_copy(update={"presentation": view})
    if options.include_record_facts:
        if recorded_ledger is None:
            raise ValueError("result_durable_ledger_required")
        projection, chain = recorded_ledger
        if (
            projection.brain_run_id != result.brain_run_id
            or projection.tenant_id != request.principal.tenant_id
            or projection.user_id != request.principal.user_id
            or projection.outcome != result.outcome.value
            or not projection.is_terminal
            or not projection.structural_integrity.ok
            or not chain.intact
            or chain.brain_run_id != result.brain_run_id
            or chain.event_count != projection.event_count
            or projection.steps != trace.steps()
            or projection.event_count != len(trace.events)
            or projection.step_counts.get(STEP_ENGINE_INVOKED, 0) != int(translated)
        ):
            raise ValueError("result_durable_ledger_rejected")
        receipt = RecordFacts(
            source_ref=f"brain:{result.brain_run_id}:ledger",
            event_count=projection.event_count,
            recorded_engine_invocations=int(translated),
        )
        summary = {
            "en": "Durable ledger readback: {n} recorded events, {calls} recorded Engine invocations. These are run-record observations, not proof of other business effects.",
            "nl": "Teruglezing van het duurzame logboek: {n} vastgelegde gebeurtenissen, {calls} vastgelegde Engine-aanroepen. Dit zijn rungegevens, geen bewijs van andere bedrijfsacties.",
            "fa": "بازخوانی دفتر پایدار: {n} رخداد ثبت‌شده و {calls} فراخوانی ثبت‌شدهٔ Engine. این‌ها داده‌های ثبت‌شدهٔ همین اجرا هستند و عملیات تجاری دیگر را اثبات نمی‌کنند.",  # noqa: RUF001 - intentional Persian prose
        }[options.language].format(n=receipt.event_count, calls=("۱" if translated else "۰") if options.language == "fa" else int(translated))  # noqa: RUF001 - intentional Persian digits
        output = output.model_copy(
            update={
                "schema_version": "1.1",
                "record_facts": receipt,
                "evidence_summary": f"{output.evidence_summary} {summary}",
            }
        )
    return output


def _write_business_result(request, result, trace, options, explanation, closed):
    from app.brain.contracts import BrainOutcome, BusinessReadTaskProof
    from app.youtab_chat.schemas import PUBLIC_PRICE_OPERATION, StructuredBusinessRead

    proof = result.task_proof
    parsed = StructuredBusinessRead.from_text(request.utterance)
    principal = request.principal
    if parsed is None and isinstance(proof, BusinessReadTaskProof) and principal.surface == "chat":
        if proof.operation_id == PUBLIC_PRICE_OPERATION:
            parsed = StructuredBusinessRead.signed_public_price(request.utterance, proof.workspace_id)
        intent = StructuredBusinessRead.contextual_intent(request.utterance)
        if intent is not None and intent[1] == proof.operation_id:
            # The writer uses the server-minted proof, not another catalog lookup.
            # The original sentence and receipt hashes are still checked below.
            parsed = StructuredBusinessRead(
                workspace_id=proof.workspace_id, tool_name="registered.read",
                source_id=proof.source_id, source_version=proof.source_version,
                operation_id=proof.operation_id, entity_id=proof.entity_id, language=intent[0],
            )
    # Chat's established bridge uses Principal.session_id for the conversation
    # ID; the account session is separately checked by the archive transaction.
    # Inference's principal instead carries its actual account/key authority.
    session_matches = (
        principal.session_id == request.thread_id and proof.account_session_id is not None
        if principal.surface == "chat" else proof.account_session_id == principal.session_id
    )
    verified = [e for e in trace.events if e.step == "business_read_verified"]
    verified_detail = dict(verified[0].detail) if len(verified) == 1 else {}
    if isinstance(proof, BusinessReadTaskProof) and proof.operation_id == PUBLIC_PRICE_OPERATION:
        from app.security.registered_read_worker import (
            APPLE_NL_IPHONE17_ORIGIN, APPLE_NL_IPHONE17_PATH,
            APPLE_NL_PRICE_ORACLE_ORIGIN, APPLE_NL_PRICE_ORACLE_PATH,
        )

        provenance = verified_detail.pop("public_price_provenance", None)
        sources = {
            "source": APPLE_NL_IPHONE17_ORIGIN + APPLE_NL_IPHONE17_PATH,
            "readback": APPLE_NL_PRICE_ORACLE_ORIGIN + APPLE_NL_PRICE_ORACLE_PATH,
        }
        if not isinstance(provenance, dict) or set(provenance) != set(sources) or any(
            not isinstance(provenance[label], dict) or provenance[label].get("source_url") != expected
            for label, expected in sources.items()
        ):
            raise ValueError("result_business_proof_rejected")
    engine_steps = [event for event in trace.events if event.step in ("engine_selected", "engine_invoked")]
    translations = [event for event in trace.events if event.step == "business_read_translation_verified"]
    translated = bool(engine_steps or translations or result.decision is not None)
    if translated:
        from .schemas import PdfPaymentTranslation

        if (
            parsed is None or result.decision is None
            or result.decision.sovereignty_class != "local" or result.decision.substituted
            or [event.step for event in engine_steps] != ["engine_selected", "engine_invoked"]
            or len(translations) != 1 or len(verified) != 1
            or not engine_steps[0].step_index < engine_steps[1].step_index < translations[0].step_index < verified[0].step_index
            or not PdfPaymentTranslation.model_validate(translations[0].detail).matches_original(request.utterance, parsed)
        ):
            raise ValueError("result_business_translation_rejected")
    if (
        not isinstance(proof, BusinessReadTaskProof) or parsed is None
        or result.outcome is not BrainOutcome.COMPLETED
        or request.native_history or options.include_record_facts
        or proof.brain_run_id != result.brain_run_id
        or proof.tenant_id != principal.tenant_id or proof.user_id != principal.user_id
        or not session_matches
        or proof.customer_key_id != principal.customer_key_id
        or proof.thread_id != (request.thread_id or principal.session_id)
        or (request.memory_workspace is not None and
            proof.workspace_id != request.memory_workspace.workspace_id)
        or proof.workspace_id != parsed.workspace_id or proof.source_id != parsed.source_id
        or proof.source_version != parsed.source_version or proof.operation_id != parsed.operation_id
        or proof.entity_id != parsed.entity_id
        or proof.request_sha256 != explanation["request_sha256"]
        or proof.response_sha256 != hashlib.sha256(result.content.encode()).hexdigest()
        or closed.detail.get("task_proof") != proof.model_dump()
        or len(verified) != 1 or verified_detail != {
            "source_id": proof.source_id, "source_version": proof.source_version,
            "primary_receipt_sha256": proof.primary_receipt_sha256,
            "readback_receipt_sha256": proof.readback_receipt_sha256,
            "response_sha256": proof.response_sha256,
        }
    ):
        raise ValueError("result_business_proof_rejected")
    if not parsed.matches_observation(request.utterance, json.loads(result.content)):
        raise ValueError("result_business_original_scope_rejected")
    title, decision, assurance, *_ = _BUSINESS_COPY[options.language]
    if translated:
        decision = {
            "fa": "مدل سؤال را به DSL ترجمه کرد و سیمرغ نتیجهٔ منبع را با بازخوانی مستقل تأیید کرد.",
            "en": "The model translated the question to DSL, and Simorgh verified the source result by independent readback.",
            "nl": "Het model vertaalde de vraag naar DSL en Simorgh verifieerde het bronresultaat met een onafhankelijke herlezing.",
        }[options.language]
    explanation.update(
        verification="verified", decision_summary=decision, evidence_summary=title,
        assurance_summary=assurance,
        facts={"source_id": proof.source_id, "source_version": proof.source_version,
               "operation_id": proof.operation_id, "response_sha256": proof.response_sha256},
        evidence_refs=(f"brain:{result.brain_run_id}:business_read_verified",
                       f"brain:{result.brain_run_id}:run_closed",
                       proof.primary_receipt_sha256, proof.readback_receipt_sha256),
        business_report=_business_report(result.content, options.language,
                                         export_formats=options.export_formats,
                                         exported_at=closed.occurred_at.isoformat(),
                                         chart_kind=options.chart_kind),
    )
    # This projection runs only AFTER the original business-read proof gate.
    # A verified read of an incomplete review is not a healthy-company verdict.
    document=json.loads(result.content)
    rows=document.get("rows",[]) if isinstance(document,dict) else []
    if rows and isinstance(rows[0],dict) and rows[0].get("kind")=="financial_oversight":
        status=rows[0].get("review_status")
        if not isinstance(status,str) or status not in {"incomplete","recorded_source_review_only"}:raise ValueError("financial_review_status_invalid")
        copy={
            "en":("The financial review has incomplete coverage.","The declared financial sources were reviewed.",
                  "Findings retain their source references;missing checks remain visible. Predictions are conditional. This is not an audit opinion or a company-health certification;no financial action was performed."),
            "nl":("De financiële beoordeling heeft onvolledige dekking.","De opgegeven financiële bronnen zijn beoordeeld.",
                  "Bevindingen behouden hun bronverwijzingen;ontbrekende controles blijven zichtbaar. Voorspellingen zijn voorwaardelijk. Dit is geen accountantsverklaring of bevestiging van de financiële gezondheid;er is geen financiële handeling uitgevoerd."),
            "fa":("پوشش بررسی مالی ناقص است.","منابع مالی اعلام‌شده بررسی شدند.",
                  "یافته‌ها ارجاع به منبع دارند و کنترل‌های انجام‌نشده مشخص‌اند. پیش‌بینی‌ها مشروط هستند. این گزارش نظر حسابرسی یا تأیید سلامت شرکت نیست و هیچ عملیات مالی انجام نشده است."),
        }[options.language]
        explanation.update(decision_summary=copy[0] if status=="incomplete" else copy[1],assurance_summary=copy[2])
        explanation["facts"]["financial_review_status"]=status
    return ResultExplanation(**explanation)
