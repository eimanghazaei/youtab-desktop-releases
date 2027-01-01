"""Validate a proposed arithmetic DSL and verify it against the source."""

from __future__ import annotations

import json


def translated_calculation(source: str, proposal: str, *, reference_for, verify_program) -> tuple[str, str] | None:
    """Validate an untrusted existing DSL envelope, align its AST, then compute.

    None means ordinary model prose. A claimed but invalid DSL is refused.
    No caller/model proof, Python, authority or extra request fields are accepted.
    """
    if not proposal.lstrip().startswith("{"):
        return None
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("translation_duplicate_key")
            obj[key] = value
        return obj
    try:
        obj = json.loads(proposal, object_pairs_hook=unique,
                         parse_constant=lambda _: (_ for _ in ()).throw(ValueError("translation_nonfinite")))
    except ValueError:
        if "code_first_only" in proposal:
            raise ValueError("translation_invalid_json") from None
        return None
    if not isinstance(obj, dict) or "code_first_only" not in obj:
        return None
    if (set(obj) != {"model", "code_first_only", "messages"} or obj["model"] != "simorgh"
            or obj["code_first_only"] is not True or not isinstance(obj["messages"], list)
            or len(obj["messages"]) != 1 or not isinstance(obj["messages"][0], dict)
            or set(obj["messages"][0]) != {"role", "content"} or obj["messages"][0]["role"] != "user"):
        raise ValueError("translation_invalid_envelope")
    program = obj["messages"][0]["content"]
    if not isinstance(program, str) or len(program) > 320:
        raise ValueError("translation_invalid_program")
    answer = verify_program(source, program)
    # Execute the source-aligned stages, retaining their individual boundaries
    # even when the model used an equivalent nested arithmetic expression.
    return reference_for(source), answer


def verify_translated_program(source: str, program: str, *, reference_for, parse_program, calculate) -> str:
    """Recheck source meaning and exact arithmetic at each proof consumer."""
    reference = reference_for(source)
    if reference is None:
        raise ValueError("translation_source_mismatch")
    expected, actual = parse_program(reference), parse_program(program)
    if expected != actual:
        # A linear chain may be inlined without losing a source operation.
        # Compare ASTs, not totals: no constant folding, reassociation, omitted
        # stages or changed dependencies. Branching/earlier references retain
        # the strict stage-by-stage contract.
        expanded = expected[0]
        for stage in expected[1:]:
            count = [0]
            def inline(node, previous=expanded, uses=count):
                if node == ("ans",):
                    uses[0] += 1
                    return previous
                if node[0] == "ref":
                    raise ValueError("translation_source_mismatch")
                return tuple(inline(x, previous, uses) if isinstance(x, tuple) else x for x in node)
            current = inline(stage)
            if count[0] != 1:
                raise ValueError("translation_source_mismatch")
            expanded = current
        if len(actual) != 1 or actual[0] != expanded:
            raise ValueError("translation_source_mismatch")
    answer = calculate(program)
    if answer is None or calculate(reference) != answer:
        raise ValueError("translation_calculation_not_verified")
    return answer
