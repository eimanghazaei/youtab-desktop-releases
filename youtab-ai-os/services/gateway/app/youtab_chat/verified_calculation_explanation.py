"""Bounded model presentation of a completed, independently verified calculation."""

import asyncio
import hashlib
import json
import logging
from collections.abc import Callable

from app.brain.contracts import ArithmeticTaskProof, BrainOutcome, BrainResult
from app.cognitive.model_router.models import ModelIdentity
from app.engine_registry import DeploymentMode, RegistryContractError, get_engine_registry
from app.i18n.resolver import detect_message_language
from app.inference.schemas import ChatCompletionMessage, ChatCompletionsRequest
from app.inference.service import execute_compatible_inference
from app.usage.contracts import UsageRefused
from app.youtab_chat.code_first import match_calculation
from app.youtab_chat.code_first_eval import verified_operations
from app.youtab_chat.executors.protocol import ExecutorProtocol, JsonSchemaDefinition, JsonSchemaFormat, UsageSnapshot
from app.youtab_chat.result_writer import ResultExplanation, ResultWritingOptions, _display_localize, write_result

log = logging.getLogger(__name__)
LOCAL_PLAN_TIMEOUT = 60  # Includes cold model loading on the admitted local provider.
AdmitExplanationModel = Callable[[], tuple[str, ModelIdentity, ExecutorProtocol] | None]
_OPERATIONS = {"+": "add", "-": "subtract", "*": "multiply", "/": "divide", "**": "power"}
_WORDS = {
    "fa": {"+": "به‌علاوهٔ", "-": "منهای", "*": "ضربدر", "/": "تقسیم بر", "**": "به توان"},
    "en": {"+": "plus", "-": "minus", "*": "times", "/": "divided by", "**": "to the power of"},
    "nl": {"+": "plus", "-": "min", "*": "keer", "/": "gedeeld door", "**": "tot de macht"},
}
_SYMBOLS = {"+": "+", "-": "−", "*": "×", "/": "÷", "**": "^"}


def _expression(source):
    matched = match_calculation(source)
    if not matched:
        raise ValueError("calculation source unavailable")
    left, op, right = matched
    if op in _OPERATIONS:
        return f"{left} {op} {right}"
    return left if op in {"chain", "evaluate"} else None


def _step_evidence(engine_id: str, identity: ModelIdentity, rows):
    try:
        engine = get_engine_registry().engine_for(identity.provider, identity.variant)
    except RegistryContractError:
        return {}, False, False
    if engine.engine_id != engine_id:
        raise ValueError("explanation engine identity mismatch")
    structured = engine.capabilities.structured_output
    if not structured and engine.deployment_mode != DeploymentMode.CLOUD:
        return {}, False, False
    if not rows:
        return {}, False, False  # Domain-specific proofs retain the existing emphasis contract.
    local = engine.deployment_mode == DeploymentMode.LOCAL and not engine.data_egress
    return {chr(ord("A") + index): row for index, row in enumerate(rows)}, local, structured


def _step_format(ids: list[str]) -> JsonSchemaFormat:
    schema = {
        "type": "object", "additionalProperties": False, "required": ["steps"],
        "properties": {"steps": {
            "type": "array", "minItems": len(ids), "maxItems": len(ids),
            "items": {
                "type": "object", "additionalProperties": False, "required": ["id", "style"],
                "properties": {
                    "id": {"type": "string", "enum": ids},
                    "style": {"type": "string", "enum": ["words", "equation"]},
                },
            },
        }},
    }
    return JsonSchemaFormat(type="json_schema", json_schema=JsonSchemaDefinition(
        name="verified_calculation_steps", schema=schema,
    ))


def _render_plan(content, evidence, language):
    """Only complete, ordered references to local evidence can select a template."""
    def unique(pairs):
        data = dict(pairs)
        if len(data) != len(pairs):
            raise ValueError("duplicate key")
        return data

    if not isinstance(content, str) or len(content) > 2048:
        return None
    try:
        plan = json.loads(content, object_pairs_hook=unique)
    except (ValueError, RecursionError):
        return None
    if not isinstance(plan, dict) or set(plan) != {"steps"}:
        return None
    steps = plan["steps"]
    if not isinstance(steps, list) or not steps or len(steps) != len(evidence):
        return None
    lines = []
    for (key, (op, left, right, value)), item in zip(evidence.items(), steps, strict=True):
        if (not isinstance(item, dict) or set(item) != {"id", "style"}
                or item["id"] != key or item["style"] not in ("words", "equation")):
            return None
        left, right, value = (_display_localize(n, language) for n in (left, right, value))
        if item["style"] == "equation":
            # Parenthesize negative and fractional operands to preserve precedence.
            a, b = (f"({n})" if "/" in n or n.startswith("-") else n for n in (left, right))
            line = f"{a} {_SYMBOLS[op]} {b} = {value}"
        else:
            phrase = f"{left} {_WORDS[language][op]} {right}"
            if language == "fa":
                line = f"{phrase} برابر {value} است."
            else:
                line = f"{phrase} {'is' if language == 'nl' else 'equals'} {value}."
        lines.append(line)
    return "\n".join(lines)


def calculation_result_view(turn, result: BrainResult) -> ResultExplanation:
    language = (turn.request.language or "").split("-", 1)[0]
    if language not in {"en", "fa", "nl"}:
        detected, _ = detect_message_language(turn.request.utterance)
        language = "fa" if detected is not None and detected.code.startswith("fa") else "en"
        if turn.request.utterance.lstrip().lower().startswith(("bereken ", "eerst ", "vermenigvuldig ")):
            language = "nl"
    return write_result(
        request=turn.request, result=result, trace=turn.trace(), options=ResultWritingOptions(language=language)
    )


def verified_projection(
    *,
    view: ResultExplanation,
    result: BrainResult,
    source: str,
    tenant_id: str,
    user_id: str,
) -> dict:
    """The model selects templates. Only the server binds numeric facts and status."""
    proof = result.task_proof
    if (view.run_id != result.brain_run_id or view.lifecycle != "completed"
            or view.verification != "verified" or not isinstance(proof, ArithmeticTaskProof)
            or proof.mode != "code_only" or result.outcome is not BrainOutcome.COMPLETED
            or proof.brain_run_id != view.run_id or proof.request_sha256 != view.request_sha256
            or proof.tenant_id != tenant_id or proof.user_id != user_id
            or hashlib.sha256(source.encode()).hexdigest() != proof.request_sha256
            or hashlib.sha256(result.content.encode()).hexdigest() != proof.response_sha256):
        raise ValueError("invalid verified calculation")
    expression = _expression(source)
    return dict(language=view.language, verifier=proof.verifier,
                rounded="exact_fraction" in view.facts,
                rows=verified_operations(expression, result.content) if expression else [],
                result=result.content, method=view.evidence_summary, precision=view.assurance_summary)


async def explain_verified_calculation(*, view, result, source, tenant_id, user_id, admit_model):
    try:
        facts = verified_projection(view=view, result=result, source=source,
                                    tenant_id=tenant_id, user_id=user_id)
    except ValueError:
        return None, None
    return await explain_projection(facts, tenant_id, user_id, admit_model)


async def explain_projection(facts, tenant_id, user_id, admit_model: AdmitExplanationModel, *,
                             run_id=None, save_delivery=None):

    # Never send source text, receipts or persistent identifiers.
    projection = {
        "language": facts["language"],
        "verifier": facts["verifier"],
        "has_rounded_display": facts["rounded"],
    }
    try:
        admitted = admit_model()
        if admitted is None:
            return None, None
        engine_id, identity, executor = admitted
        evidence, local, structured = _step_evidence(engine_id, identity, facts["rows"])
        instruction = ("Choose the emphasis for explaining this verified calculation. Reply with exactly "
                       "method for how the result was checked, or precision for how to interpret it.")
        if evidence:
            operations = []
            for key, (op, left, right, value) in evidence.items():
                item = {"id": key, "operation": _OPERATIONS[op]}
                if local:
                    item.update(left=left, right=right, result=value)
                operations.append(item)
            projection["operations"] = operations
            if local:
                # Preserve exact decimal/fraction strings including any labelled approximation.
                projection["final_result"] = facts["result"]
            instruction = (
                "Propose a presentation plan. Return only JSON with steps in the supplied operation order. "
                "Use every id exactly once. Choose style words for a single operation and equation or words "
                "for each longer step. Return only id and style per step. Do not calculate, repeat numbers "
                "or give a verdict."
            )
            if not structured:
                # Text-only providers still have to pass the exact same closed plan validator.
                instruction += ' Shape: {"steps":[{"id":"A","style":"words"}]}. No Markdown.'
        request = ChatCompletionsRequest(
            model=engine_id,
            messages=[
                ChatCompletionMessage(role="system", content=instruction),
                ChatCompletionMessage(role="user", content=json.dumps(projection)),
            ],
            temperature=0,
            response_format=_step_format(list(evidence)) if evidence and structured else None,
            max_tokens=32 + 24 * len(evidence) if evidence else 16,
        )
        def render(selection):
            if selection.tool_calls or selection.finish_reason != "stop":
                return None
            if evidence:
                return _render_plan(selection.content, evidence, facts["language"])
            choices = {"method": facts["method"], "precision": facts["precision"]}
            return choices.get(selection.content.strip())

        def settle_explanation(selection, usage, reservation_id, measured):
            return save_delivery(render(selection), usage, reservation_id, measured)

        timeout = LOCAL_PLAN_TIMEOUT if local else (12 if evidence else 5)
        async with asyncio.timeout(timeout):
            selection, usage = await execute_compatible_inference(
                request, tenant_id=tenant_id, user_id=user_id, model_identity=identity, executor=executor,
                **({"explanation_run_id": run_id} if run_id else {}),
                **({"settle_explanation": settle_explanation} if save_delivery else {}),
            )
    except UsageRefused:
        # The bounded dispatcher distinguishes saturation from unavailable governance.
        raise
    except Exception as exc:
        # Optional presentation must not replace the completed, verified result.
        log.warning("verified_calculation_explanation unavailable kind=%s", type(exc).__name__)
        return None, None

    return render(selection), usage
