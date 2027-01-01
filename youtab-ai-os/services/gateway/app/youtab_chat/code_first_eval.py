"""Bounded deterministic arithmetic and exact display rendering."""

from __future__ import annotations

import ast
import re
from decimal import ROUND_HALF_UP, Decimal, localcontext
from fractions import Fraction

_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٫−×÷", "01234567890123456789.-*/")  # noqa: RUF001 - arithmetic normalization
_NUMBER = r"-?\d{1,16}(?:\.\d{1,16})?"
_LITERAL = re.compile(r"\d{1,16}(?:\.\d{1,16})?", re.ASCII)


# R4 P2: exact multi-step arithmetic, English, Persian and Dutch, zero-LLM.
#
#   expr    := term (('+'|'-') term)*        a + p%  means  a * (1 + p/100)
#   term    := unary (('*'|'/') unary)*
#   unary   := ('-'|'+') unary | power
#   power   := postfix ('**' unary)?         integer exponent, |n| <= 64
#   postfix := primary ('%' ('of' unary)?)?  p% = p/100 ; p% of x = p/100 * x
#   primary := NUMBER | ans | '(' expr ')'
#   steps   := expr (';'|then|سپس|بعد) [op] expr ...   a step that starts with an
#                                                       operator continues from `ans`
#
# Parsed once into a small tree, evaluated twice (Fraction exact, Decimal 80
# digits) and both must agree. No eval, no names, no float.
# ---------------------------------------------------------------------------
_CHAIN_CHARS = str.maketrans({"÷": "/", "٪": "%", "^": "**", "\u061b": ";", "\u200c": " "})
_CHAIN_TOKEN = re.compile(r"\d+(?:\.\d+)?|\*\*|[-+*/%();]|[^\s\d\-+*/%();]+")
_CHAIN_PHRASES_BY_START: dict[str, list[tuple[list[str], str]]] = {}
for _phrase, _symbol in [
    # R4 tasks.ordinal: only explicit earlier numeric steps, never inferred entities.
    ("the first result", "ref1"), ("first result", "ref1"),
    ("the second result", "ref2"), ("second result", "ref2"),
    ("نتیجه اول", "ref1"), ("نتیجه دوم", "ref2"),
    ("het eerste resultaat", "ref1"), ("eerste resultaat", "ref1"),
    ("het tweede resultaat", "ref2"), ("tweede resultaat", "ref2"),
    ("and then", ";"), ("و سپس", ";"), ("en daarna", ";"), ("en vervolgens", ";"),
    ("and after that", ";"), ("after that", ";"), ("و بعد از آن", ";"), ("بعد از آن", ";"),
    ("to the power of", "**"), ("multiplied by", "*"), ("multiply by", "*"),
    ("divided by", "/"), ("divide by", "/"), ("times", "*"), ("plus", "+"), ("add", "+"),
    ("minus", "-"), ("subtract", "-"), ("percent", "%"), ("of", "of"), ("then", ";"),
    ("result", "ans"), ("ans", "ans"),
    ("به علاوه", "+"), ("بعلاوه", "+"), ("به اضافه", "+"), ("باضافه", "+"),
    ("منهای", "-"), ("ضربدر", "*"), ("ضرب در", "*"), ("تقسیم بر", "/"),
    ("به توان", "**"), ("درصد", "%"), ("از", "of"), ("سپس", ";"), ("و بعد", ";"),
    ("بعد", ";"), ("حاصل", "ans"), ("نتیجه", "ans"),
    ("tot de macht", "**"), ("gedeeld door", "/"), ("deel door", "/"),
    ("vermenigvuldigd met", "*"), ("maal", "*"), ("keer", "*"),
    ("min", "-"), ("procent", "%"), ("van", "of"),
    ("daarna", ";"), ("vervolgens", ";"), ("uitkomst", "ans"), ("resultaat", "ans"),
]:
    _words = _phrase.split()
    _CHAIN_PHRASES_BY_START.setdefault(_words[0], []).append((_words, _symbol))
for _candidates in _CHAIN_PHRASES_BY_START.values():
    _candidates.sort(key=lambda pair: -len(pair[0]))
_CHAIN_OPS = {"+", "-", "*", "/", "**", "%", "(", ")", ";", "of", "ans"}
_MAX_STEPS = 10
_MAX_NODES = 80
_MAX_EXPONENT = 64


def _chain_tokens(text: str) -> list[str] | None:
    """Text -> tokens (numbers, operators, `of`, `ans`, `;`), or None if any word is unknown."""
    if not text or len(text) > 320 or "\u200b" in text:
        return None
    # R4 ordinal dependencies: read the order of subtraction explicitly.
    # The remaining text is still consumed in full by the closed grammar.
    for phrase, expression in (
        ("subtract the second result from the first result", "first result minus second result"),
        ("نتیجه دوم را از نتیجه اول کم کن", "نتیجه اول منهای نتیجه دوم"),
        ("trek het tweede resultaat af van het eerste resultaat", "eerste resultaat min tweede resultaat"),
    ):
        text = re.sub(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", expression, text, flags=re.IGNORECASE)
    raw = _CHAIN_TOKEN.findall(text.lower().translate(_DIGITS).translate(_CHAIN_CHARS))
    out: list[str] = []
    i = 0
    while i < len(raw):
        token = raw[i]
        for words, symbol in _CHAIN_PHRASES_BY_START.get(token, ()):
            if raw[i:i + len(words)] == words:
                out.append(symbol)
                i += len(words)
                break
        else:
            if token in _CHAIN_OPS:
                out.append(token)
            elif token[0].isdigit():
                if not _LITERAL.fullmatch(token):
                    return None
                out.append(token)
            else:
                return None
            i += 1
    return out


class _ChainParser:
    def __init__(self, tokens: list[str]):
        self.tokens, self.pos, self.nodes = tokens, 0, 0

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self, expected=None):
        token = self.peek()
        if token is None or (expected is not None and token != expected):
            raise ValueError("unexpected token")
        self.pos += 1
        return token

    def node(self, *parts):
        self.nodes += 1
        if self.nodes > _MAX_NODES:
            raise ValueError("expression too long")
        return parts

    def parse(self):
        tree = self.expr()
        if self.peek() is not None:
            raise ValueError("trailing tokens")
        return tree

    def expr(self):
        left = self.term()
        while self.peek() in ("+", "-"):
            op = self.take()
            right = self.term()
            if right[0] == "pct":                    # a + p%  ->  a * (1 + p/100)
                left = self.node("addpct", op, left, right[1])
            else:
                left = self.node("bin", op, left, right)
        return left

    def term(self):
        left = self.unary()
        while self.peek() in ("*", "/"):
            op = self.take()
            left = self.node("bin", op, left, self.unary())
        return left

    def unary(self):
        if self.peek() in ("-", "+"):
            op = self.take()
            inner = self.unary()
            return self.node("neg", inner) if op == "-" else inner
        return self.power()

    def power(self):
        base = self.postfix()
        if self.peek() == "**":
            self.take()
            return self.node("pow", base, self.unary())
        return base

    def postfix(self):
        value = self.primary()
        if self.peek() == "%":
            self.take()
            if self.peek() == "of":
                self.take()
                return self.node("pctof", value, self.unary())
            return self.node("pct", value)
        return value

    def primary(self):
        token = self.take()
        if token == "(":
            inner = self.expr()
            self.take(")")
            return inner
        if token == "ans":
            return self.node("ans")
        if token in ("ref1", "ref2"):
            return self.node("ref", int(token[-1]) - 1)
        if token[0].isdigit():
            return self.node("num", token)
        raise ValueError("unexpected token")


def _chain_eval(tree, number, ans, previous=(), *, record=None):
    def evaluate(node):
        return _chain_eval(node, number, ans, previous, record=record)

    kind = tree[0]
    if record is not None and (kind in {"pct", "pctof", "addpct"}
                               or (kind == "neg" and tree[1][0] != "num")):
        raise ValueError("no complete presentation for this operation")
    if kind == "num":
        return number(tree[1])
    if kind == "ans":
        if ans is None:
            raise ValueError("no previous result")
        return ans
    if kind == "ref":
        if tree[1] >= len(previous):
            raise ValueError("task reference must name an earlier result")
        return previous[tree[1]]
    if kind == "neg":
        return -evaluate(tree[1])
    if kind == "pct":
        return evaluate(tree[1]) / number(100)
    if kind == "pctof":
        return evaluate(tree[1]) / number(100) * evaluate(tree[2])
    if kind == "addpct":
        base = evaluate(tree[2])
        share = base * evaluate(tree[3]) / number(100)
        return base + share if tree[1] == "+" else base - share
    if kind == "pow":
        base = evaluate(tree[1])
        exponent = evaluate(tree[2])
        if exponent != int(exponent) or abs(int(exponent)) > _MAX_EXPONENT:
            raise ArithmeticError("power out of bounds")
        n = int(exponent)
        exact = Fraction(base)
        if (abs(exact.numerator).bit_length() + exact.denominator.bit_length()) * abs(n) > 4000:
            raise ArithmeticError("power out of bounds")
        if base == 0 and n < 0:
            raise ZeroDivisionError("zero to a negative power")
        value = base ** n
        if record is not None:
            record(("**", base, exponent, value))
        return value
    left = evaluate(tree[2])
    right = evaluate(tree[3])
    op = tree[1]
    if op == "+":
        value = left + right
    elif op == "-":
        value = left - right
    elif op == "*":
        value = left * right
    elif right == 0:
        raise ZeroDivisionError("division by zero")
    else:
        value = left / right
    if record is not None:
        record((op, left, right, value))
    return value


def _evaluate_expression(node, source: str, number):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        literal = ast.get_source_segment(source, node)
        if literal is not None and _LITERAL.fullmatch(literal):
            return number(literal)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate_expression(node.operand, source, number)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        left = _evaluate_expression(node.left, source, number)
        right = _evaluate_expression(node.right, source, number)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        return left / right
    raise ValueError("unsupported_arithmetic_expression")


def render(value: Fraction, *, decimal=Decimal) -> tuple[str, str | None]:
    """Exact decimal when it terminates; otherwise 12 places, plus the exact fraction."""
    den = value.denominator
    for prime in (2, 5):
        while den % prime == 0:
            den //= prime
    with localcontext() as context:
        context.prec = 200
        if den == 1:
            text = format(decimal(value.numerator) / decimal(value.denominator), "f")
            if Fraction(text) != value:
                raise ArithmeticError("bounded exact rendering exceeded")
            exact = None
        else:
            quotient = decimal(value.numerator) / decimal(value.denominator)
            text = format(quotient.quantize(decimal("1e-12"), rounding=ROUND_HALF_UP), "f")
            exact = f"{value.numerator}/{value.denominator}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text in ("-0", ""):
        text = "0"
    if len(text) > 80:
        raise ArithmeticError("bounded calculation output exceeded")
    return text, exact


def _check_numeric_agreement(exact: Fraction, approx: Decimal) -> None:
    tolerance = abs(exact) * Fraction(1, 10 ** 60) + Fraction(1, 10 ** 70)
    if abs(Fraction(approx) - exact) > tolerance:
        raise ArithmeticError("independent calculation verification failed")


def _run_chain(text: str, *, decimal, evaluate) -> list[dict]:
    tokens = _chain_tokens(text)
    if not tokens:
        raise ValueError("not arithmetic")
    groups: list[list[str]] = [[]]
    for token in tokens:
        if token == ";":
            groups.append([])
        else:
            groups[-1].append(token)
    if len(groups) > _MAX_STEPS or any(not group for group in groups):
        raise ValueError("empty or too many steps")
    if len(groups) == 1:
        # A standalone formula must be entirely numeric. Keep dates and
        # natural-language fragments out of the automatic calculation path.
        formula = text.translate(_DIGITS)
        if not re.fullmatch(r"[0-9.()+*/^ \-]+", formula) or re.fullmatch(
            r"\d{1,4}([/-])\d{1,2}\1\d{1,4}", formula
        ):
            raise ValueError("ambiguous standalone expression")
    if not any(t[0].isdigit() for t in tokens):
        raise ValueError("no number")
    steps: list[dict] = []
    exact_ans: Fraction | None = None
    decimal_ans: Decimal | None = None
    exact_previous: list[Fraction] = []
    decimal_previous: list[Decimal] = []
    for index, group in enumerate(groups):
        if index and group[0] in ("+", "-", "*", "/", "**"):
            group = ["ans", *group]
        if index == 0 and "ans" in group:
            raise ValueError("no previous result")
        if len(group) == 1 and index == 0:
            raise ValueError("a single number is not a calculation")
        tree = _ChainParser(group).parse()
        if len(groups) == 1 and sum(token[0].isdigit() for token in group) < 2:
            raise ValueError("a signed number is not a calculation")
        exact = Fraction(evaluate(tree, Fraction, exact_ans, exact_previous))
        if abs(exact.numerator).bit_length() + exact.denominator.bit_length() > 4000:
            raise ArithmeticError("chain result out of bounds")
        with localcontext() as context:
            context.prec = 80
            approx = evaluate(tree, decimal, decimal_ans, decimal_previous)
        _check_numeric_agreement(exact, approx)
        value, fraction = render(exact, decimal=decimal)
        step = {"step": index + 1, "input": " ".join(group), "value": value}
        if fraction:
            step["exact"] = fraction
        steps.append(step)
        exact_ans, decimal_ans = exact, approx
        exact_previous.append(exact)
        decimal_previous.append(approx)
    return steps


def verified_operations(text: str, expected: str) -> list[tuple[str, str, str, str]]:
    """Replay the approved expression, checking intermediate operands and results too."""
    rational, decimal = [], []

    def collect(tree, number, ans, previous):
        rows = rational if number is Fraction else decimal
        if tree[0] not in {"bin", "pow"}:
            raise ValueError("incomplete operation trace")
        value = _chain_eval(tree, number, ans, previous, record=rows.append)
        if len(rows) > _MAX_STEPS:
            raise ValueError("operation trace too long")
        return value

    last = _run_chain(text, decimal=Decimal, evaluate=collect)[-1]
    answer = f"{last['exact']} (≈ {last['value']})" if "exact" in last else last["value"]
    if answer != expected or not rational:
        raise ValueError("operation trace does not match verified answer")
    operations = []
    for (op, *values), (other_op, *approx) in zip(rational, decimal, strict=True):
        if op != other_op:
            raise ValueError("operation mismatch")
        numbers = []
        for value, estimate in zip(values, approx, strict=True):
            _check_numeric_agreement(value, estimate)
            display, fraction = render(value)
            numbers.append(fraction or display)
        left, right, result = numbers
        operations.append((op, left, right, result))
    return operations


def evaluate_chain(text: str, *, decimal=Decimal, evaluate=_chain_eval) -> list[dict] | None:
    try:
        return _run_chain(text, decimal=decimal, evaluate=evaluate)
    except (ValueError, ArithmeticError, IndexError, RecursionError, TypeError):
        return None


def evaluate_operands(left: str, operator: str, right: str, *, decimal=Decimal) -> str:
    if operator == "evaluate":
        tree = ast.parse(left, mode="eval")
        with localcontext() as context:
            context.prec = 80
            actual = _evaluate_expression(tree.body, left, decimal)
        expected = _evaluate_expression(tree.body, left, Fraction)
        if any(isinstance(node, ast.Div) for node in ast.walk(tree)):
            # A division can round an intermediate even if the final rational terminates.
            tolerance = abs(expected) * Fraction(1, 10 ** 60) + Fraction(1, 10 ** 70)
            if abs(Fraction(actual) - expected) > tolerance:
                raise ArithmeticError("independent calculation verification failed")
            rendered, exact = render(expected, decimal=decimal)
            answer = f"{exact} (≈ {rendered})" if exact else rendered
            if len(answer) > 80:
                raise ArithmeticError("bounded calculation output exceeded")
            return answer
        if Fraction(actual) != expected:
            raise ArithmeticError("independent calculation verification failed")
        rendered = format(actual, "f")
        if len(rendered) > 80:
            raise ArithmeticError("bounded calculation output exceeded")
        return "0" if actual == 0 else rendered.rstrip("0").rstrip(".") if "." in rendered else rendered
    # At most 32 decimal digits per operand, hence 80 digits suffice exactly.
    if operator == "/":
        expected = Fraction(left) / Fraction(right)
        with localcontext() as context:
            context.prec = 80
            actual = decimal(left) / decimal(right)
        tolerance = abs(expected) * Fraction(1, 10 ** 60) + Fraction(1, 10 ** 70)
        if abs(Fraction(actual) - expected) > tolerance:
            raise ArithmeticError("independent calculation verification failed")
        rendered, exact = render(expected, decimal=decimal)
        return f"{exact} (≈ {rendered})" if exact else rendered
    with localcontext() as context:
        context.prec = 80
        a, b = decimal(left), decimal(right)
        actual = a * b if operator == "*" else a + b if operator == "+" else a - b
    a, b = Fraction(left), Fraction(right)
    expected = a * b if operator == "*" else a + b if operator == "+" else a - b
    if Fraction(actual) != expected:
        raise ArithmeticError("independent calculation verification failed")
    rendered = format(actual, "f")
    return "0" if actual == 0 else rendered.rstrip("0").rstrip(".") if "." in rendered else rendered
