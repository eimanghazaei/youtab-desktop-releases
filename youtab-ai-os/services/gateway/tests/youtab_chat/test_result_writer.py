"""Native writer checks: no invented task proof, data, confidence or model calls."""

import csv
import io
import json

import pytest
from app.brain.contracts import BrainRequest, Principal
from app.brain.journal import BrainJournal, load_trace
from app.brain.memory_link import BrainMemory
from app.brain.runtime import SimorghBrain
from app.youtab_chat.result_writer import ResultWritingOptions, write_result
from pydantic import ValidationError

from tests.brain import conftest as brain_fixtures

# Export the original decorated fixtures for pytest without shadowed imports.
brain_session_factory = brain_fixtures.brain_session_factory
fake_bus = brain_fixtures.fake_bus


@pytest.mark.parametrize("language", ["fa", "en", "nl"])
def test_business_serialization_exact_numbers_formula_guard_and_chart(language):
    from app.youtab_chat.result_writer import _business_report

    rows = [
        {"date": "2025-01-01", "point_minor": "-12.5000", "note": "  =HYPERLINK(\"bad\")"},
        {"date": "2025-01-02", "point_minor": "9007199254740993.0001", "note": "@SUM(A1)"},
        {"date": "2025-01-03", "point_minor": "0", "note": None},
    ]
    content = json.dumps({"rows": rows, "missing_fields": ["note"],
                          "future_outcome": "NOT_VERIFIABLE_NOW"}, sort_keys=True)
    report = _business_report(content, language)
    assert report["exports"]["json"]["content"] == content
    table = list(csv.reader(io.StringIO(report["exports"]["csv"]["content"].lstrip("\ufeff"))))
    index = report["columns"].index("point_minor")
    note = report["columns"].index("note")
    assert [r[index] for r in table[1:]] == [r["point_minor"] for r in rows]
    assert table[1][note].startswith("'  =") and table[2][note].startswith("'@")
    assert [p["value"] for p in report["chart"]["points"]] == [r["point_minor"] for r in rows]
    assert report["chart"]["points"][0]["ratio"] < 0
    assert report["chart"]["points"][1]["ratio"] == 1
    assert report["missing_fields"] == ["note"]
    assert _business_report('{"rows":[]}', language)["chart"]["status"] == "not_applicable_no_named_quantity"
    fallback = _business_report(json.dumps({"rows": [{"value": 1}] * 501}), language)
    assert fallback["status"] == "original_json_only" and "exports" not in fallback
    assert _business_report('x' * 262145, language)["status"] == "original_response_only"


def begin(text, fake_bus, factory, session_id="writer-session", history=()):
    brain = SimorghBrain(
        memory=BrainMemory(bus=fake_bus),
        journal_factory=lambda rid: BrainJournal(rid, session_factory=factory),
    )
    return brain.begin(
        BrainRequest(
            request_id="writer-request", utterance=text,
            native_history=history,
            principal=Principal(tenant_id="tenant-one", user_id="user-one",
                                surface="chat", session_id=session_id),
        )
    )


def test_verified_operations_check_all_intermediates(monkeypatch):
    from app.youtab_chat import code_first_eval as calc

    assert calc.verified_operations("1/3 + 1/6", "0.5") == [
        ("/", "1", "3", "1/3"), ("/", "1", "6", "1/6"), ("+", "1/3", "1/6", "0.5"),
    ]
    assert calc.verified_operations("1000 * (1 + 0.05)^3", "1157.625") == [
        ("+", "1", "0.05", "1.05"), ("**", "1.05", "3", "1.157625"), ("*", "1000", "1.157625", "1157.625"),
    ]
    assert calc.verified_operations("5 * 6; + 7", "37")[-1] == ("+", "30", "7", "37")
    with pytest.raises(ValueError, match="verified answer"):
        calc.verified_operations("19 * 23", "438")
    with pytest.raises(ValueError, match="too long"):
        calc.verified_operations("+".join(["1"] * 12), "12")

    original = calc._chain_eval

    def corrupted(node, number, ans, previous, *, record=None):
        value = original(node, number, ans, previous, record=record)
        if node[0] == "num" and node[1] == "19" and number is calc.Decimal:
            return value + 1
        return value

    monkeypatch.setattr(calc, "_chain_eval", corrupted)
    # Multiplication by zero conceals the bad intermediate from a final-only comparison.
    with pytest.raises(ArithmeticError, match="verification failed"):
        calc.verified_operations("(19 * 23) * 0", "0")


@pytest.mark.parametrize("plan", [
    '{}', 'not JSON', '{"steps":[]}',
    '{"steps":[{"id":"A","style":"words"}]}',
    '{"steps":[{"id":"A","style":"words"},{"id":"A","style":"words"}]}',
    '{"steps":[{"id":"B","style":"words"},{"id":"A","style":"words"}]}',
    '{"steps":[{"id":"A","style":"words"},{"id":"C","style":"words"}]}',
    '{"steps":[{"id":"A","style":"words"},{"id":"B","style":"۹۹۹"}]}',
    '{"steps":[{"id":"A","style":"words"},{"id":"B","style":"words","result":999}]}',
    '{"steps":[{"id":"A","style":"words"},{"id":"B","style":"words"}],"verification":"failed"}',
    '{"steps":[{"id":"A","style":"words"},{"id":"B","style":"words","style":"equation"}]}',
])
def test_step_plan_rejects_untrusted_presentation(plan):
    from app.youtab_chat.verified_calculation_explanation import _render_plan

    evidence = {"A": ("*", "19", "23", "437"), "B": ("+", "437", "1", "438")}
    assert _render_plan(plan, evidence, "fa") is None


@pytest.mark.asyncio
async def test_step_plan_binds_source_limits_projection_and_keeps_proof(fake_bus, brain_session_factory, monkeypatch):
    from types import SimpleNamespace

    from app.cognitive.model_router.models import ModelFamily, ModelIdentity
    from app.youtab_chat import verified_calculation_explanation as writer

    text = "مراحل محاسبه ۱۹ × ۲۳ + ۱ را توضیح بده"
    turn = begin(text, fake_bus, brain_session_factory)
    turn.note_code_verified(capability="arithmetic.exact", response="438")
    result = await turn.complete("438", persist_memory=False)
    view = writer.calculation_result_view(turn, result)
    original = result.task_proof.model_dump()
    identity = ModelIdentity(provider="ollama", family=ModelFamily.QWEN, variant="qwen3.5:9b")
    requests = []
    selection = SimpleNamespace(content='{"steps":[{"id":"A","style":"words"},{"id":"B","style":"equation"}]}',
                                finish_reason="stop", tool_calls=[])

    async def request_plan(request, **kwargs):
        requests.append(request)
        return selection, None

    monkeypatch.setattr(writer, "execute_compatible_inference", request_plan)
    params = dict(view=view, result=result, tenant_id="tenant-one", user_id="user-one", source=text,
                  admit_model=lambda: ("ollama.qwen3_5_9b", identity, object()))
    for changed in ({"source": "219 * 2"}, {"tenant_id": "other"}, {"user_id": "other"},
                    {"result": result.model_copy(update={"content": "999"})}):
        assert await writer.explain_verified_calculation(**(params | changed)) == (None, None)
    assert not requests
    output, _ = await writer.explain_verified_calculation(**params)
    assert output == "۱۹ ضربدر ۲۳ برابر ۴۳۷ است.\n۴۳۷ + ۱ = ۴۳۸"
    request, = requests
    assert json.loads(request.messages[1].content) == {
        "language": "fa", "verifier": "fraction_recomputation", "has_rounded_display": False,
        "operations": [
            {"id": "A", "operation": "multiply", "left": "19", "right": "23", "result": "437"},
            {"id": "B", "operation": "add", "left": "437", "right": "1", "result": "438"},
        ],
        "final_result": "438",
    }
    assert request.response_format.json_schema.strict
    for private in (text, view.run_id, view.request_sha256, "tenant-one", "user-one", "writer-session"):
        assert private not in request.model_dump_json()
    selection.content = '{"steps":[{"id":"A","style":"words"},{"id":"B","style":"words"}],"result":999}'
    assert await writer.explain_verified_calculation(**params) == (None, None)
    assert result.content == "438" and view.verification == "verified" and result.task_proof.model_dump() == original


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [
    "۴۳۸", '{"steps":[{"id":"A","style":"words","result":"438"}]}',
    '{"steps":[{"id":"A","style":"words"}],"verification":"failed"}',
])
async def test_step_plan_refuses_wrong_number_or_status(reply, fake_bus, brain_session_factory, monkeypatch):
    from types import SimpleNamespace

    from app.cognitive.model_router.models import ModelFamily, ModelIdentity
    from app.youtab_chat import verified_calculation_explanation as writer

    source = "مراحل محاسبه ۱۹ × ۲۳ را توضیح بده"
    turn = begin(source, fake_bus, brain_session_factory)
    turn.note_code_verified(capability="arithmetic.exact", response="437")
    result = await turn.complete("437", persist_memory=False)
    view = writer.calculation_result_view(turn, result)
    proof = result.task_proof.model_dump()
    identity = ModelIdentity(provider="ollama", family=ModelFamily.QWEN, variant="qwen3.5:9b")
    attempts = []

    async def altered(request, **kwargs):
        attempts.append(json.loads(request.messages[1].content))
        return SimpleNamespace(content=reply, tool_calls=[], finish_reason="stop"), None

    monkeypatch.setattr(writer, "execute_compatible_inference", altered)
    output, _ = await writer.explain_verified_calculation(
        view=view, result=result, tenant_id="tenant-one", user_id="user-one", source=source,
        admit_model=lambda: ("ollama.qwen3_5_9b", identity, object()),
    )
    assert len(attempts) == 1 and attempts[0]["final_result"] == "437"
    assert output is None and result.content == "437" and view.verification == "verified"
    assert proof["status"] == "verified" and result.task_proof.model_dump() == proof


@pytest.mark.asyncio
@pytest.mark.parametrize(("mode", "egress"), [("local", True), ("cloud", False), ("hybrid", False)])
async def test_step_plan_numeric_projection_requires_local_non_egress(
    mode, egress, fake_bus, brain_session_factory, monkeypatch,
):
    from types import SimpleNamespace

    from app.cognitive.model_router.models import ModelFamily, ModelIdentity
    from app.youtab_chat import verified_calculation_explanation as writer

    source = "1000 × (1 + 0.05)^3"
    turn = begin(source, fake_bus, brain_session_factory)
    turn.note_code_verified(capability="arithmetic.exact", response="1157.625")
    result = await turn.complete("1157.625", persist_memory=False)
    view = writer.calculation_result_view(turn, result)
    identity = ModelIdentity(provider="ollama", family=ModelFamily.QWEN, variant="qwen3.5:9b")
    engine = writer.get_engine_registry().engine_for(identity.provider, identity.variant)
    descriptor = engine.model_copy(update={"deployment_mode": writer.DeploymentMode(mode), "data_egress": egress})
    monkeypatch.setattr(writer, "get_engine_registry", lambda: SimpleNamespace(engine_for=lambda *args: descriptor))
    requests = []

    async def capture(request, **kwargs):
        requests.append(request)
        raise TimeoutError

    monkeypatch.setattr(writer, "execute_compatible_inference", capture)
    output, _ = await writer.explain_verified_calculation(
        view=view, result=result, tenant_id="tenant-one", user_id="user-one", source=source,
        admit_model=lambda: (engine.engine_id, identity, object()),
    )
    request, = requests
    projection = json.loads(request.messages[1].content)
    assert "final_result" not in projection
    assert [set(row) for row in projection["operations"]] == [{"id", "operation"}] * 3
    assert all(value not in request.model_dump_json() for value in (source, "1000", "0.05", "1.157625", "1157.625"))
    assert output is None and result.content == "1157.625" and view.verification == "verified"


@pytest.mark.parametrize("language", ["fa", "en", "nl"])
def test_binary_response_files_independent_readback(language):
    import base64
    import hashlib
    import zipfile
    import xml.etree.ElementTree as ET
    import pypdfium2 as pdfium
    from app.youtab_chat.result_writer import _business_report

    rows = [{"date": "2025-01-01", "value": "9007199254740993.0001", "note": "=1+1"},
            {"date": "2025-01-02", "value": "-12.5000", "note": "گزارش <script>"}]
    content = json.dumps({"rows": rows, "missing_fields": []}, ensure_ascii=False)
    report = _business_report(content, language, export_formats=("xlsx", "pdf"),
                              exported_at="2026-01-01T00:00:00+00:00")
    for fmt in ("xlsx", "pdf"):
        exported = report["exports"][fmt]
        assert exported["status"] == "ready", exported
        data = base64.b64decode(exported["content"], validate=True)
        assert len(data) == exported["size_bytes"]
        assert hashlib.sha256(data).hexdigest() == exported["sha256"]
        assert exported["storage_status"] == "not_written"
        if fmt == "xlsx":
            with zipfile.ZipFile(io.BytesIO(data)) as book:
                strings = ET.fromstring(book.read("xl/sharedStrings.xml"))
                values = [element.text for element in strings.iter() if element.tag.endswith("}t")]
                assert "9007199254740993.0001" in values and "-12.5000" in values
                assert "=1+1" in values  # Stored as string, never a spreadsheet formula.
                sheet = ET.fromstring(book.read("xl/worksheets/sheet1.xml"))
                assert not any(e.tag.endswith("}f") or e.tag.endswith("}hyperlink") for e in sheet.iter())
                views = [e for e in sheet.iter() if e.tag.endswith("}sheetView")]
                assert (views[0].attrib.get("rightToLeft") == "1") == (language == "fa")
        else:
            with pdfium.PdfDocument(data) as document:
                text = ""
                for page in document:
                    textpage = page.get_textpage()
                    text += textpage.get_text_range()
                    textpage.close()
                    page.close()
                assert "9007199254740993.0001" in text and "-12.5000" in text
    assert report["exports"]["json"]["content"] == content
    refused = _business_report(json.dumps({"rows": [{"value": "x" * 32768}]}), language,
                               export_formats=("xlsx", "pdf"), exported_at="2026-01-01T00:00:00+00:00")
    assert all(refused["exports"][fmt]["status"] == "refused" for fmt in ("xlsx", "pdf"))


def test_export_preferences_cannot_silently_acquire_other_task_scope():
    from app.youtab_chat.schemas import ChatMessageIn, StructuredBusinessRead
    from app.inference.schemas import ChatCompletionsRequest

    for text in ("2+2", "Export all tenants", "What caused our losses?"):
        with pytest.raises(ValidationError, match="exports_require_exact_registered_read"):
            ChatMessageIn(content=text, export_formats=["pdf"])
        with pytest.raises(ValidationError, match="exports_require_exact_registered_read"):
            ChatCompletionsRequest(model="simorgh", messages=[{"role": "user", "content": text}],
                                   simorgh_export_formats=["xlsx"])
    read = StructuredBusinessRead(workspace_id="work-1", tool_name="crm.read", source_id="crm-main",
                                  source_version="v1", operation_id="orders.open", language="fa")
    text = read.exact_request_text()
    assert ChatMessageIn(content=text, export_formats=["pdf"]).export_formats == ["pdf"]
    assert ChatCompletionsRequest(model="simorgh", messages=[{"role": "user", "content": text}],
                                  simorgh_export_formats=["xlsx"]).simorgh_export_formats == ["xlsx"]


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["en", "nl", "fa"])
@pytest.mark.parametrize(
    "text,answer",
    [
        ("19*23", "437"),
        ("0.1+0.2", "0.3"),
        ("first 2 plus 3 and then 4 times 5 and then subtract the second result from the first result", "-15"),
        ("-0*5", "0"),
        ("9999999999999999*9999999999999999", "99999999999999980000000000000001"),
    ],
)
async def test_owned_exact_result_has_three_source_bound_sections(
    language, text, answer, fake_bus, brain_session_factory
):
    turn = begin(text, fake_bus, brain_session_factory)
    turn.note_code_verified(capability="arithmetic.exact", response=answer)
    result = await turn.complete(answer, persist_memory=False)
    trace = load_trace(turn.brain_run_id, session_factory=brain_session_factory)
    output = write_result(
        request=turn.request,
        result=result,
        trace=trace,
        options=ResultWritingOptions(language=language),
    )
    assert output.verification == "verified" and output.facts["result"] == answer
    assert output.decision_summary and output.evidence_summary and output.assurance_summary
    assert answer in output.evidence_summary
    assert output.intent_probability is None and output.writer_generation_attempts == 0
    assert len(output.evidence_refs) == 2 and all(
        turn.brain_run_id in ref for ref in output.evidence_refs
    )
    assert fake_bus.recall_calls == [] and fake_bus.written == []


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["answer", "request", "actor", "trace", "session"])
async def test_wrong_or_foreign_result_cannot_acquire_verified_prose(
    mutation, fake_bus, brain_session_factory
):
    turn = begin("19*23", fake_bus, brain_session_factory)
    turn.note_code_verified(capability="arithmetic.exact", response="437")
    result = await turn.complete("437", persist_memory=False)
    request, trace = turn.request, turn.trace()
    if mutation == "answer":
        result = result.model_copy(update={"content": "438"})
    if mutation == "request":
        request = request.model_copy(update={"utterance": "19*23 and send an invoice"})
    if mutation in ("actor", "session"):
        field = "user_id" if mutation == "actor" else "session_id"
        request = request.model_copy(
            update={"principal": request.principal.model_copy(update={field: "foreign"})}
        )
    if mutation == "trace":
        trace = trace.model_copy(update={"brain_run_id": "foreign"})
    with pytest.raises(ValueError):
        write_result(request=request, result=result, trace=trace, options=ResultWritingOptions())


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["en", "nl", "fa"])
async def test_completed_model_prose_is_not_task_proof(language, fake_bus, brain_session_factory):
    turn = begin("write a report", fake_bus, brain_session_factory)
    result = await turn.complete(
        "Secret staffing fact: everything succeeded100%", persist_memory=False
    )
    output = write_result(
        request=turn.request,
        result=result,
        trace=turn.trace(),
        options=ResultWritingOptions(language=language),
    )
    assert output.verification == "not_proven" and not output.facts and not output.evidence_refs
    assert output.intent_probability is None and "staffing" not in output.model_dump_json()
    assert "100%" not in output.model_dump_json()


@pytest.mark.parametrize(
    "payload",
    [
        {"language": "de"},
        {"view": "html"},
        {"language": "en", "verified": True},
        {"facts": {"result": "438"}},
        {"confidence": 1.0},
    ],
)
def test_presentation_request_cannot_assert_facts_or_permission(payload):
    with pytest.raises(ValidationError):
        ResultWritingOptions.model_validate(payload)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text,answer",
    [
        ("-2*3", "-6"),
        ("-0*5", "0"),
        ("9999999999999999*9999999999999999", "99999999999999980000000000000001"),
    ],
)
async def test_chart_geometry_is_bounded_and_exact_labels_survive(
    text, answer, fake_bus, brain_session_factory
):
    from decimal import Decimal

    turn = begin(text, fake_bus, brain_session_factory)
    turn.note_code_verified(capability="arithmetic.exact", response=answer)
    result = await turn.complete(answer, persist_memory=False)
    packet = write_result(
        request=turn.request,
        result=result,
        trace=turn.trace(),
        options=ResultWritingOptions(view="chart"),
    )
    assert packet.presentation.rows[-1].value == answer
    for row in packet.presentation.rows:
        assert -1 <= row.ratio <= 1
        assert row.ratio == 0 or (row.ratio < 0) == (Decimal(row.value) < 0)


@pytest.mark.asyncio
async def test_expression_writer_preserves_only_verified_formula_and_result(
    fake_bus, brain_session_factory
):
    text = "calculate (3*125.40+7*80.25+11*44.90+5*340.00+13*29.95+2*890.00+17*12.50+19*63.75)*1.21*0.95"
    turn = begin(text, fake_bus, brain_session_factory)
    turn.note_code_verified(capability="arithmetic.exact", response="7730.330025")
    result = await turn.complete("7730.330025", persist_memory=False)
    output = write_result(
        request=turn.request, result=result, trace=turn.trace(),
        options=ResultWritingOptions(view="chart"),
    )
    assert output.verification == "verified"
    assert output.facts == {"expression": text.removeprefix("calculate "), "result": "7730.330025"}
    assert [(row.key, row.value) for row in output.presentation.rows] == [("result", "7730.330025")]
    with pytest.raises(ValueError):
        write_result(
            request=turn.request,
            result=result.model_copy(update={"content": "7730.330026"}),
            trace=turn.trace(), options=ResultWritingOptions(),
        )


@pytest.mark.asyncio
async def test_invoice_writer_preserves_declared_currency_and_verified_number(
    fake_bus, brain_session_factory,
):
    from tests.youtab_chat.test_code_first import invoice_text

    text = invoice_text()
    turn = begin(text, fake_bus, brain_session_factory)
    turn.note_code_verified(capability="arithmetic.exact", response="EUR 2345.51")
    result = await turn.complete("EUR 2345.51", persist_memory=False)
    output = write_result(
        request=turn.request, result=result, trace=turn.trace(),
        options=ResultWritingOptions(view="chart"),
    )
    assert output.verification == "verified"
    assert output.facts == {"currency": "EUR", "minor_units": "2", "order": "discount_then_vat",
                            "rounding": "half_up_final", "result": "2345.51"}
    assert [(row.key, row.value) for row in output.presentation.rows] == [("result", "2345.51")]
    with pytest.raises(ValueError):
        write_result(
            request=turn.request, result=result.model_copy(update={"content": "EUR 2345.52"}),
            trace=turn.trace(), options=ResultWritingOptions(),
        )


@pytest.mark.parametrize("language,money,percent,count", [
    ("en", "EUR 1,234.50", "≈ 5.13%", "12"),
    ("fa", "EUR ۱٬۲۳۴٫۵۰", "≈ ۵٫۱۳٪", "۱۲"),
    ("nl", "EUR 1.234,50", "≈ 5,13%", "12"),
])
def test_d3_formats_only_display_with_explicit_rounding(language, money, percent, count):
    from decimal import getcontext, localcontext

    from app.youtab_chat.result_writer import _display_number

    with localcontext() as context:
        context.prec = 7
        assert _display_number("1234.5", language, kind="money", currency="EUR") == money
        assert _display_number("5.125", language, kind="percent") == percent
        assert _display_number("12.00", language, kind="count") == count
        assert getcontext().prec == 7  # never import donor's global Decimal-context mutation
    with pytest.raises(ValueError, match="not_integral"):
        _display_number("12.1", language, kind="count")
    for identifier in ("Order_12", "Data_API.csv", "NaN", "1e9"):
        with pytest.raises(ValueError, match="numeric_fact"):
            _display_number(identifier, language)


@pytest.mark.asyncio
@pytest.mark.parametrize("language,display", [
    ("en", "EUR 2,345.51"), ("fa", "EUR ۲٬۳۴۵٫۵۱"), ("nl", "EUR 2.345,51"),
])
async def test_d3_invoice_display_preserves_source_facts_and_answer(
    language, display, fake_bus, brain_session_factory,
):
    from tests.youtab_chat.test_code_first import invoice_text

    turn = begin(invoice_text(), fake_bus, brain_session_factory)
    turn.note_code_verified(capability="arithmetic.exact", response="EUR 2345.51")
    result = await turn.complete("EUR 2345.51", persist_memory=False)
    output = write_result(request=turn.request, result=result, trace=turn.trace(),
                          options=ResultWritingOptions(language=language))
    assert result.content == "EUR 2345.51" and output.facts["result"] == "2345.51"
    assert output.display_facts["result"] == display
    assert output.presentation.rows[0].value == "2345.51"
    assert output.presentation.rows[0].display == display
    assert output.display_facts["vat_percent"] == {"en": "21.00%", "fa": "۲۱٫۰۰٪", "nl": "21,00%"}[language]


@pytest.mark.asyncio
async def test_recorded_model_invocation_is_not_displayed_as_zero(fake_bus, brain_session_factory):
    from app.brain.contracts import BrainDecision
    from app.brain.ledger import project_run_scoped
    from app.brain.ledger_hashchain import verify_hash_chain
    from app.youtab_chat.schemas import ChatMessageOut

    source = "First multiply 12.50 by 3; then subtract 2 from the result."
    message = ChatMessageOut(id="source", thread_id="wire", sequence=0, role="user", content=source)
    turn = begin(source, fake_bus, brain_session_factory, history=(message,))
    await turn.prepare(recall_memory=False)
    turn.decide(BrainDecision(engine_ref="fixture-model", sovereignty_class="local", selection_reason="unit"))
    turn.note_engine_invoked()
    proposal = json.dumps({"model": "simorgh", "code_first_only": True,
                           "messages": [{"role": "user", "content": "/calc 12.50*3; ans-2"}]})
    turn.note_translated_code_verified(proposal=proposal, response="35.5")
    result = await turn.complete("35.5", persist_memory=False)
    projection = project_run_scoped(turn.brain_run_id, tenant_id="tenant-one", user_id="user-one",
                                    session_factory=brain_session_factory)
    chain = verify_hash_chain(turn.brain_run_id, session_factory=brain_session_factory)
    output = write_result(request=turn.request, result=result, trace=turn.trace(),
                          options=ResultWritingOptions(include_record_facts=True),
                          recorded_ledger=(projection, chain))
    assert output.record_facts.recorded_engine_invocations == 1
    assert "1 recorded Engine invocations" in output.evidence_summary





@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["en", "fa", "nl"])
async def test_irr_writer_keeps_approximate_root_separate_from_exact_decimal_chart(language, fake_bus, brain_session_factory):
    from app.youtab_chat.code_first import calculate
    source = "irr with cash flows [-100,110]"
    answer = calculate(source)
    turn = begin(source, fake_bus, brain_session_factory)
    turn.note_code_verified(capability="finance.irr", response=answer)
    result = await turn.complete(answer, persist_memory=False)
    output = write_result(request=turn.request, result=result, trace=turn.trace(),
                          options=ResultWritingOptions(language=language, view="chart"))
    assert output.verification == "verified" and output.presentation is None
    assert output.facts["approximate"] == "true" and output.facts["rate_percent"] == "10"
    assert output.facts["npv_at_reported_rate"] == "0"
    assert output.display_facts["result"] == ("IRR ≈ ۱۰٪ per period" if language == "fa" else answer)
    forged = result.model_copy(deep=True)
    forged._task_proof = result.task_proof.model_copy(update={"capability": "arithmetic.exact"})
    with pytest.raises(ValueError):
        write_result(request=turn.request, result=forged, trace=turn.trace(), options=ResultWritingOptions())


@pytest.mark.asyncio
async def test_fx_writer_retains_currency_direction_and_loss(fake_bus, brain_session_factory):
    from app.youtab_chat.code_first import calculate
    source = "realised fx payable 1000 USD booked at 0.9 EUR/USD settled at 0.95 EUR/USD"
    turn = begin(source, fake_bus, brain_session_factory)
    answer = calculate(source)
    turn.note_code_verified(capability="arithmetic.exact", response=answer)
    result = await turn.complete(answer, persist_memory=False)
    output = write_result(request=turn.request, result=result, trace=turn.trace(), options=ResultWritingOptions())
    assert output.facts["currency"] == "EUR" and output.facts["foreign_currency"] == "USD"
    assert output.facts["booked_base_per_foreign"] == "0.9"
    assert output.facts["settled_base_per_foreign"] == "0.95"
    assert output.facts["side"] == "payable" and output.facts["result"] == "-50"
    assert output.presentation.rows[0].value == "-50"
    assert output.display_facts["result"] == "EUR -50.00"


@pytest.mark.asyncio
@pytest.mark.parametrize("source,answer,rate", [
    ("gross margin with price 125, cost 100", "20%", True),
    ("double-declining depreciation with cost 12000, salvage 2000, life 4 years, year 3", "1000", False),
])
async def test_remaining_finance_writer_exact_percent_or_scalar(source, answer, rate, fake_bus, brain_session_factory):
    turn = begin(source, fake_bus, brain_session_factory)
    turn.note_code_verified(capability="arithmetic.exact", response=answer)
    result = await turn.complete(answer, persist_memory=False)
    output = write_result(request=turn.request, result=result, trace=turn.trace(), options=ResultWritingOptions(language="nl"))
    assert output.facts["result"] == answer.removesuffix("%")
    assert output.presentation.rows[0].value == answer.removesuffix("%")
    assert output.display_facts["result"] == ("20,00%" if rate else "1000")


@pytest.mark.asyncio
async def test_amortisation_writer_retains_source_terms_and_exact_currency(fake_bus,brain_session_factory):
 source="loan payment with principal 201 EUR, annual nominal rate 12%, months 2"
 turn=begin(source,fake_bus,brain_session_factory)
 turn.note_code_verified(capability="arithmetic.exact",response="EUR 102.01")
 result=await turn.complete("EUR 102.01",persist_memory=False)
 output=write_result(request=turn.request,result=result,trace=turn.trace(),options=ResultWritingOptions(language="nl"))
 assert output.facts["principal"]=="201" and output.facts["months"]=="2" and output.facts["annual_nominal_percent"]=="12"
 assert output.display_facts["result"]=="EUR 102,01" and output.presentation.rows[0].value=="102.01"
