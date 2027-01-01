# Adapted pure R4 numerical/feature module; canonical upload/Brain owns execution and authority.
"""A fitted model, published with the certificate that it really fitted.

Why this is an operation and not a `forecast`
---------------------------------------------
`coverage.NOT_PUBLISHED` refuses `forecast`, and it is right to: a prediction is not a fact
about the data. This module does not smuggle one back in. What it publishes is a MODEL — the
coefficients it solved, the diagnostics that bound them, and a certificate that the published
coefficients really are the least-squares / IRLS solution of THESE rows:

* linear: the normal equations `Xᵀ(y − Xb) ≈ 0` hold on the PUBLISHED coefficients,
  recomputed from the fitting rows, and `R²` is re-derived from the residuals rather than
  reported.
* logistic: the gradient of the log-likelihood at the published β is ~0, and the accuracy is
  re-counted row by row.

A prediction is published under its own method, `model_apply_recompute`: the dot product is
re-derived from the stored coefficients and must match the published number exactly, and the
answer says when an input lies outside the range the model was trained on. The prediction
therefore carries the model it came from, never the authority of a count.

Determinism
-----------
No randomness anywhere: the sample is the first N rows in id order, the holdout split is a
fixed interleave, IRLS starts from zero and stops at a fixed iteration cap. The same rows and
the same hyperparameters give the same coefficients on a given build — which is what makes a
"two-seed" comparison meaningful at all.
"""
from __future__ import annotations

import math
from decimal import Context, Decimal, InvalidOperation, localcontext
from typing import Any, Iterable

from .predictive_common import Refusal, RefusalCode

#: Every cap lives here, is published in the catalog, and is enforced in `normalise_hyper`.
#: A cap is not a policy argument: it stops a typo (200000000 iterations) from becoming an
#: outage, and the answer always echoes what was used.
CAPS: dict[str, Any] = {
    "features": 8,
    "sample": {"default": 2000, "min": 50, "max": 20000},
    "iterations": {"default": 60, "min": 1, "max": 500},
    "tolerance": {"default": 1e-7, "min": 1e-12, "max": 1e-2},
    "l2": {"default": 0.0, "min": 0.0, "max": 100.0},
    "test_split": {"default": 0.2, "min": 0.0, "max": 0.5},
    # How many categories a text column may have before it stops being a category and starts
    # being an identifier. A category with thousands of values does not describe a row, it
    # names it — and a design that can name every row fits the sample and nothing else.
    "categories": 20,
    # Below this many rows, "distinct/total > 0.5" says nothing: 3 categories in 5 rows is a
    # perfectly ordinary category. The ratio test only carries weight on a sample big enough
    # for a repeat to be evidence of repetition.
    "identifier_sample": 20,
    # The fitted matrix after encoding (one column per numeric feature, k-1 per category).
    "design": 32,
}

KINDS = ("linear", "logistic")

#: How far the published coefficients may sit from the exact solution of their own rows.
#: Not a fudge factor for a bad fit — a fit that misses this is refused, not published.
_NORMAL_EQUATION_TOLERANCE = 1e-6
#: How far the published β may sit from an independent solve of the same rows, relative to its
#: own magnitude. Tight enough to catch a coefficient rounded to three decimals; loose enough
#: to accept two well-conditioned float solutions of the same problem.
_SOLUTION_TOLERANCE = 1e-6
_LOGISTIC_GRADIENT_TOLERANCE = 1e-4
_PLACES = Decimal("0.000000000001")


def _num(value: Any) -> Decimal:
    """A published number: twelve decimals, with enough precision for its magnitude.

    A near-zero standard error makes `t` enormous (1e16 and up), and the default decimal
    context then refuses to quantize it — an overflow in the middle of publishing a good fit.
    """
    number = Decimal(str(float(value)))
    if not number.is_finite() or abs(number) < Decimal("0.000000000001"):
        return Decimal(0)
    with localcontext() as context:
        context.prec = 40
        return number.quantize(_PLACES)


def _short(value: Any) -> str:
    """A number as a person would write it: 50, not 50.000000000000."""
    try:
        number = Decimal(str(float(value)))
    except (TypeError, ValueError, InvalidOperation):
        return str(value)
    if not number.is_finite():
        return str(value)
    text = format(number.normalize(), "f")
    return "0" if text in ("-0", "") else text


def _float(value: Any) -> float | None:
    """A row value as a float, or None when it is absent or not a number."""
    if value is None:
        return None
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        number = float(Decimal(str(value)))
    except (InvalidOperation, ValueError, TypeError):
        return None
    return number if math.isfinite(number) else None


def normalise_hyper(raw: dict | None) -> dict:
    """Clamp the requested hyperparameters into their declared ranges, and say what changed.

    The user may set any of these; nothing outside the range is honoured silently — the answer
    carries `adjusted`, so "I asked for 1e6 iterations" reads as "capped at 500", not as a
    number that quietly became something else.
    """
    raw = raw or {}
    adjusted: list[str] = []

    def pick(name: str) -> float:
        spec = CAPS[name]
        asked = raw.get(name)
        if asked is None and name == "test_split":
            asked = raw.get("split")
        if asked is None:
            return float(spec["default"])
        try:
            value = float(asked)
        except (TypeError, ValueError):
            adjusted.append(name)
            return float(spec["default"])
        if not math.isfinite(value):
            adjusted.append(name)
            return float(spec["default"])
        if value < spec["min"] or value > spec["max"]:
            adjusted.append(name)
            return float(min(max(value, spec["min"]), spec["max"]))
        return value

    hyper = {
        "sample": int(pick("sample")),
        "iterations": int(pick("iterations")),
        "tolerance": pick("tolerance"),
        "l2": pick("l2"),
        "test_split": pick("test_split"),
        "standardize": bool(raw.get("standardize", True)),
    }
    if adjusted:
        hyper["adjusted"] = sorted(set(adjusted))
    return hyper


# ── linear algebra (small, dense, no dependency) ────────────────────────────────────────────

def _solve(matrix: list[list[float]], rhs: list[float]) -> list[float] | None:
    """Gaussian elimination with partial pivoting. None when the system is singular."""
    size = len(matrix)
    work = [row[:] + [rhs[index]] for index, row in enumerate(matrix)]

    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(work[row][column]))
        if abs(work[pivot][column]) < 1e-12:
            return None
        work[column], work[pivot] = work[pivot], work[column]
        head = work[column][column]
        for row in range(column + 1, size):
            factor = work[row][column] / head
            if factor == 0.0:
                continue
            for index in range(column, size + 1):
                work[row][index] -= factor * work[column][index]

    solution = [0.0] * size
    for row in range(size - 1, -1, -1):
        total = work[row][size] - sum(work[row][col] * solution[col]
                                      for col in range(row + 1, size))
        solution[row] = total / work[row][row]
    return solution


def _inverse(matrix: list[list[float]]) -> list[list[float]] | None:
    size = len(matrix)
    columns = [_solve(matrix, [1.0 if index == row else 0.0 for index in range(size)])
               for row in range(size)]
    if any(column is None for column in columns):
        return None
    return [[columns[col][row] for col in range(size)] for row in range(size)]


def _standardise(design: list[list[float]]) -> tuple[list[list[float]], list[float], list[float]]:
    """Centre and scale each feature; a constant feature gets sd 1 (and is reported)."""
    count = len(design)
    width = len(design[0])
    means, deviations = [], []
    for column in range(width):
        values = [row[column] for row in design]
        mean = sum(values) / count
        variance = sum((value - mean) ** 2 for value in values) / max(count - 1, 1)
        means.append(mean)
        deviations.append(math.sqrt(variance) or 1.0)
    scaled = [[(row[column] - means[column]) / deviations[column] for column in range(width)]
              for row in design]
    return scaled, means, deviations


def _xtx(design: list[list[float]]) -> list[list[float]]:
    width = len(design[0])
    matrix = [[0.0] * width for _ in range(width)]
    for row in design:
        for i in range(width):
            if row[i] == 0.0:
                continue
            for j in range(i, width):
                matrix[i][j] += row[i] * row[j]
    for i in range(width):
        for j in range(i):
            matrix[i][j] = matrix[j][i]
    return matrix


def _xty(design: list[list[float]], values: list[float]) -> list[float]:
    width = len(design[0])
    totals = [0.0] * width
    for row, value in zip(design, values):
        for index in range(width):
            totals[index] += row[index] * value
    return totals


# ── the model ───────────────────────────────────────────────────────────────────────────────

class FeatureSpec:
    """How one input column becomes design columns. Published with the model.

    A model that does not carry its own encoding cannot be applied to a new row: the coefficients
    would be attached to columns nobody can reconstruct. So the spec — numeric value, or one-hot
    against a named reference category — travels in the payload beside the coefficients.
    """

    def __init__(self, column: str, kind: str, categories: list[str] | None = None):
        self.column = column
        self.kind = kind                      # 'numeric' | 'categorical'
        self.categories = list(categories or [])

    @property
    def design(self) -> list[str]:
        if self.kind == "numeric":
            return [self.column]
        # k-1 dummies against the first category: with an intercept, the full set would be
        # perfectly collinear and the solution would not exist.
        return [f"{self.column}={value}" for value in self.categories[1:]]

    def encode(self, value: Any) -> list[float] | None:
        """The design values for one input, or None when the value is missing."""
        if self.kind == "numeric":
            number = _float(value)
            return None if number is None else [number]
        if value is None:
            return None
        text = str(value)
        if text not in self.categories:
            raise Refusal(RefusalCode.MISSING_SLOT,
                          f"'{text}' is not one of {self.column}'s values",
                          hint=f"one of: {', '.join(self.categories)}")
        return [1.0 if text == category else 0.0 for category in self.categories[1:]]

    def to_payload(self) -> dict:
        if self.kind == "numeric":
            return {"column": self.column, "kind": "numeric", "encoding": "value"}
        return {"column": self.column, "kind": "categorical", "encoding": "one_hot",
                "categories": list(self.categories), "reference": self.categories[0]}

    @staticmethod
    def from_payload(raw: dict) -> "FeatureSpec":
        column = str(raw.get("column") or raw.get("feature") or "")
        if not column:
            raise Refusal(RefusalCode.MISSING_SLOT,
                          "the stored model does not say which column a coefficient belongs to")
        if raw.get("encoding") == "one_hot":
            categories = [str(value) for value in raw.get("categories") or []]
            if len(categories) < 2:
                raise Refusal(RefusalCode.MISSING_SLOT,
                              f"the stored encoding for '{column}' has no categories to apply")
            return FeatureSpec(column, "categorical", categories)
        return FeatureSpec(column, "numeric")


def describe_column(rows: list[dict], column: str) -> dict:
    """What a column IS, from the values themselves rather than from a declared type.

    A declared type says "text"; only the values say whether that text is a category (a few
    repeated labels) or an identifier (a different value on every row). The difference is the
    whole difference between a feature and a way to memorise the sample.
    """
    values = [row.get(column) for row in rows if row.get(column) is not None]
    if not values:
        raise Refusal(RefusalCode.NO_MATCH, f"'{column}' has no values to learn from")

    numbers = [value for value in values if _float(value) is not None]
    if len(numbers) == len(values):
        distinct = sorted({_float(value) for value in values})
        return {"column": column, "kind": "numeric", "distinct": len(distinct), "total": len(values)}

    if numbers:
        raise Refusal(RefusalCode.MISSING_SLOT,
                      f"'{column}' mixes numbers and text in the same column",
                      hint="pick a column whose values are all one kind")

    categories = sorted({str(value) for value in values})
    return {"column": column, "kind": "text", "distinct": len(categories),
            "total": len(values), "categories": categories}


def build_encoding(rows: list[dict], features: list[str]) -> list[FeatureSpec]:
    """Decide, per input column, between a number and a one-hot, and refuse the rest.

    * numbers            -> used as they are
    * text, few values   -> one-hot against the first category (sorted, so it is stable)
    * text, many values  -> refused: that is an identifier, and encoding it would memorise rows
    """
    specs: list[FeatureSpec] = []
    problems: list[str] = []

    for column in features:
        described = describe_column(rows, column)
        if described["kind"] == "numeric":
            specs.append(FeatureSpec(column, "numeric"))
            continue

        distinct = described["distinct"]
        total = described["total"]
        if distinct < 2:
            # One value in scope is not a category, it is a constant — and k-1 dummies of a
            # one-value category is a column of nothing, which would be dropped in silence.
            problems.append(f"'{column}' has only one value ('{described['categories'][0]}')"
                            " in these rows")
            continue
        if distinct == total:
            # Every row its own value: an identifier. Encoding it would fit the sample exactly
            # and predict nothing — the classic way to publish a model that looks perfect.
            problems.append(f"'{column}' is unique ({distinct} values in {total} rows), so it is"
                            " an identifier — one-hot encoding it would memorise rows")
            continue
        if total >= CAPS["identifier_sample"] and distinct / total > 0.5:
            problems.append(f"'{column}' is nearly unique ({distinct} values in {total} rows), so"
                            " it is an identifier rather than a category")
            continue
        if distinct > CAPS["categories"]:
            problems.append(f"'{column}' has {distinct} categories, over the"
                            f" {CAPS['categories']} allowed")
            continue
        specs.append(FeatureSpec(column, "categorical", described["categories"]))

    if problems:
        raise Refusal(RefusalCode.MISSING_SLOT,
                      "; ".join(problems),
                      hint="drop it, or pick a column with a few repeated values")

    width = sum(len(spec.design) for spec in specs)
    if width > CAPS["design"]:
        raise Refusal(RefusalCode.MISSING_SLOT,
                      f"these features become {width} design columns, over the"
                      f" {CAPS['design']} allowed",
                      hint="fewer features, or fewer categories in them")
    return specs


def infer_task(rows: list[dict], label: str, declared: str | None,
               positive: str | None) -> tuple[str, str | None, dict]:
    """What the label asks for: a number (regression) or a class (classification).

    The LABEL decides, not the user: a word with two values cannot be regressed, and a number
    with many values cannot be classified. A declared kind is treated as an assertion and is
    checked against the values instead of overriding them.
    """
    described = describe_column(rows, label)
    distinct_numeric = described["kind"] == "numeric"

    if distinct_numeric:
        values = sorted({_float(row.get(label)) for row in rows if row.get(label) is not None})
        task = "logistic" if set(values) == {0.0, 1.0} else "linear"
        if task == "logistic" and declared == "linear":
            raise Refusal(RefusalCode.MISSING_SLOT,
                          f"'{label}' holds only 0 and 1, so it is a classification, not a"
                          " regression",
                          hint="drop 'linear' — the label decides the model")
        if task == "linear" and declared == "logistic":
            raise Refusal(RefusalCode.MISSING_SLOT,
                          f"'{label}' has {len(values)} distinct numbers, so it is a regression,"
                          " not a classification",
                          hint="drop 'logistic', or pick a two-valued label")
        if task == "logistic":
            # A numeric 0/1 label has no words to choose between, but "1 vs 0" is still worth
            # printing: it is which outcome the coefficients point at.
            return task, None, {"task": "classification", "distinct": len(values),
                                "values": ["0", "1"], "positive": "1",
                                "positive_inferred": True}
        return task, None, {"task": "regression", "distinct": len(values)}

    categories = described["categories"]
    if len(categories) == 1:
        raise Refusal(RefusalCode.NO_MATCH,
                      f"'{label}' has only one value ('{categories[0]}'), so there is nothing"
                      " to learn")
    if len(categories) > 2:
        raise Refusal(RefusalCode.MISSING_SLOT,
                      f"'{label}' has {len(categories)} values ({', '.join(categories[:4])}…) —"
                      " only two-valued labels are classified today",
                      hint="pick a two-valued label, e.g. a status with two states")
    if declared == "linear":
        raise Refusal(RefusalCode.MISSING_SLOT,
                      f"'{label}' is a word, so it is a classification, not a regression",
                      hint="drop 'linear' — the label decides the model")

    chosen = positive if positive in categories else categories[0]

    return "logistic", chosen, {
        "task": "classification",
        "values": categories,
        "positive": chosen,
        # True when nobody said which value is "yes" and the engine took the first alphabetically.
        # It travels with the model so the coefficients can be read back correctly.
        "positive_inferred": positive not in categories,
    }


class Fitted:
    """The published model. Everything a prediction needs travels in it."""

    def __init__(self, kind: str, label: str, features: list[str], intercept: float,
                 coefficients: list[float], *, specs: list[FeatureSpec] | None = None,
                 ranges: dict[str, dict[str, str]] | None = None,
                 diagnostics: dict, hyper: dict, standard_errors: list[float] | None = None,
                 label_task: dict | None = None):
        self.kind = kind
        self.label = label
        self.features = features
        self.intercept = intercept
        self.coefficients = coefficients
        # The encoding is part of the model: without it the coefficients attach to columns
        # nobody can reconstruct for a new row.
        self.specs = specs if specs is not None else [FeatureSpec(name, "numeric")
                                                     for name in features]
        self.ranges = ranges or {}
        self.diagnostics = diagnostics
        self.hyper = hyper
        self.standard_errors = standard_errors
        self.label_task = label_task or {}

    @property
    def design(self) -> list[str]:
        return [name for spec in self.specs for name in spec.design]

    def score(self, design: Iterable[float]) -> float:
        """The linear predictor for one DESIGN row (not one input row)."""
        return self.intercept + sum(
            weight * value for weight, value in zip(self.coefficients, design))

    def encode(self, inputs: list[Any]) -> list[float]:
        """One row of inputs (numbers and/or category names) as design values."""
        if len(inputs) != len(self.specs):
            raise Refusal(RefusalCode.MISSING_SLOT,
                          f"this model takes {len(self.specs)} inputs"
                          f" ({', '.join(spec.column for spec in self.specs)});"
                          f" {len(inputs)} were given",
                          hint=f"write {len(self.specs)} values separated by 'and'")
        design: list[float] = []
        for spec, value in zip(self.specs, inputs):
            encoded = spec.encode(value)
            if encoded is None:
                raise Refusal(RefusalCode.MISSING_SLOT,
                              f"'{spec.column}' needs a value"
                              + ("" if spec.kind == "numeric" else
                                 f" (one of {', '.join(spec.categories)})"))
            design.extend(encoded)
        return design

    def to_payload(self) -> dict:
        labels = self.design
        sources: list[str] = [spec.column for spec in self.specs for _ in spec.design]
        rows = []
        for index, name in enumerate(labels):
            entry = {"feature": name, "source": sources[index],
                     "coefficient": str(_num(self.coefficients[index]))}
            if self.standard_errors is not None:
                error = self.standard_errors[index]
                entry["std_error"] = str(_num(error))
                entry["t"] = (str(_num(self.coefficients[index] / error))
                              if error > 0 else None)
            rows.append(entry)
        return {
            "kind": self.kind,
            "task": self.kind,
            "label": self.label,
            "label_task": self.label_task,
            "features": list(self.features),
            "encodings": [spec.to_payload() for spec in self.specs],
            "intercept": str(_num(self.intercept)),
            "coefficients": rows,
            "ranges": self.ranges,
            "diagnostics": self.diagnostics,
            "hyper": self.hyper,
        }

    @staticmethod
    def from_payload(payload: dict) -> "Fitted":
        try:
            features = [str(name) for name in payload["features"]]
            specs = ([FeatureSpec.from_payload(raw) for raw in payload["encodings"]]
                     if isinstance(payload.get("encodings"), list)
                     else [FeatureSpec(name, "numeric") for name in features])
            coefficients = [float(entry["coefficient"])
                            for entry in payload["coefficients"]]
            design = [name for spec in specs for name in spec.design]
            if len(design) != len(coefficients):
                raise ValueError(f"{len(coefficients)} coefficients for {len(design)} columns"
                                 " — retrain the model")
            return Fitted(
                kind=str(payload["kind"]),
                label=str(payload["label"]),
                features=features,
                intercept=float(payload["intercept"]),
                coefficients=coefficients,
                specs=specs,
                ranges=payload.get("ranges") or {},
                diagnostics=payload.get("diagnostics") or {},
                hyper=payload.get("hyper") or {},
                label_task=payload.get("label_task") or {},
            )
        except (KeyError, TypeError, ValueError) as error:
            raise Refusal(RefusalCode.MISSING_SLOT,
                          "the stored model is incomplete, so a prediction from it would be a"
                          " guess",
                          hint=f"train the model again ({error})") from error


# ── fitting ─────────────────────────────────────────────────────────────────────────────────

def _label_reader(rows: list[dict], label: str, task: str, positive: str | None):
    """How a label becomes a number. The TASK was already inferred from the values.

    A word label keeps its meaning: the chosen positive value is 1 and the other is 0, and the
    choice travels with the model as `label_task.positive`, so "classify paid" is never confused
    with "classify unpaid" by a reader looking at the coefficients later.
    """
    raw = [row.get(label) for row in rows if row.get(label) is not None]
    if not raw:
        raise Refusal(RefusalCode.NO_MATCH, f"'{label}' has no values to learn from")

    if task == "logistic" and all(_float(value) is not None for value in raw):
        return lambda value: (_float(value) if value is not None else None)

    if task == "logistic":
        if not positive:
            raise Refusal(RefusalCode.MISSING_SLOT,
                          f"'{label}' needs to say which value counts as yes")
        return lambda value: (None if value is None
                              else 1.0 if str(value) == positive else 0.0)

    return lambda value: _float(value)


def _say(report, stage: str, fraction: float, detail: str | None = None) -> None:
    """Report progress, ignoring a caller that does not want it and any failure in reporting."""
    if report is None:
        return
    try:
        report(stage, fraction, detail)
    except Exception:      # pragma: no cover - progress must never break a fit
        pass


def _encoded_pairs(rows: list[dict], specs: list[FeatureSpec], label: str, reader
                   ) -> tuple[list[list[float]], list[float], int]:
    """Encode every row into the design matrix, dropping rows with a missing value.

    Dropping is counted, never silent: a model fitted on 40 of 120 rows is a different claim
    from one fitted on all of them, and the diagnostics say which happened.
    """
    design, values, dropped = [], [], 0
    for row in rows:
        y = reader(row.get(label))
        encoded: list[float] = []
        missing = y is None
        for spec in specs:
            piece = spec.encode(row.get(spec.column))
            if piece is None:
                missing = True
                break
            encoded.extend(piece)
        if missing:
            dropped += 1
            continue
        design.append(encoded)
        values.append(y)
    return design, values, dropped


def _split(count: int, test_split: float) -> tuple[list[int], list[int]]:
    """A deterministic interleave — every k-th row is held out, not the tail.

    Holding out the tail would silently test "the newest rows" on an id-ordered table, which
    is a different question. An interleave answers the question asked: does the fit hold on
    rows it did not see?
    """
    if test_split <= 0 or count < 20:
        return list(range(count)), []
    stride = max(int(round(1 / test_split)), 2)
    train = [index for index in range(count) if index % stride != 0]
    test = [index for index in range(count) if index % stride == 0]
    if not train or not test:
        return list(range(count)), []
    return train, test


def _r_squared(values: list[float], predicted: list[float]) -> float | None:
    mean = sum(values) / len(values)
    total = sum((value - mean) ** 2 for value in values)
    if total == 0:
        return None
    residual = sum((value - guess) ** 2 for value, guess in zip(values, predicted))
    return 1.0 - residual / total


def _residuals(values: list[float], predicted: list[float]) -> dict:
    gaps = [value - guess for value, guess in zip(values, predicted)]
    count = len(gaps)
    mean = sum(gaps) / count
    variance = sum((gap - mean) ** 2 for gap in gaps) / max(count - 1, 1)
    return {"mean": str(_num(mean)), "std": str(_num(math.sqrt(variance))),
            "min": str(_num(min(gaps))), "max": str(_num(max(gaps)))}


def _ols(design: list[list[float]], values: list[float], l2: float
         ) -> tuple[list[float], list[list[float]] | None, list[float]]:
    """Least squares on the STANDARDISED design (better conditioned), then back to raw scale."""
    scaled, means, deviations = _standardise(design)
    with_intercept = [[1.0] + row for row in scaled]
    width = len(with_intercept[0])
    matrix = _xtx(with_intercept)
    for index in range(1, width):                     # never penalise the intercept
        matrix[index][index] += l2
    rhs = _xty(with_intercept, values)
    solution = _solve(matrix, rhs)
    if solution is None:
        raise Refusal(RefusalCode.MISSING_SLOT,
                      "the features are collinear, so there is no unique fit",
                      hint="drop one of the features, or add a small penalty (l2)")
    inverse = _inverse(matrix)
    # raw scale: y = c0 + Σ c_i (x_i - m_i)/s_i
    weights = [solution[index + 1] / deviations[index] for index in range(len(deviations))]
    intercept = solution[0] - sum(weight * mean
                                  for weight, mean in zip(weights, means))
    return [intercept] + weights, inverse, deviations


def _sigmoid(value: float) -> float:
    # IRLS and the independent gradient certificate must use identical
    # exponential rounding across libm implementations. Preserve the stable
    # sign branches and saturate only below binary64's underflow point.
    with localcontext(Context(prec=48)):
        exponential = 0.0 if abs(value) > 746 else float(Decimal.from_float(-abs(value)).exp())
    if value >= 0:
        return 1.0 / (1.0 + exponential)
    return exponential / (1.0 + exponential)


def _irls(design: list[list[float]], values: list[float], l2: float,
          iterations: int, tolerance: float, report=None
          ) -> tuple[list[float], list[list[float]] | None, int, list[float]]:
    """Newton–Raphson / IRLS from zero. Fixed cap, no randomness, damped steps."""
    scaled, means, deviations = _standardise(design)
    rows = [[1.0] + row for row in scaled]
    width = len(rows[0])
    beta = [0.0] * width
    inverse = None
    used = 0

    for step in range(iterations):
        used = step + 1
        # Real progress: the solver knows how many Newton steps it has taken out of its cap.
        _say(report, "solving", 0.4 + 0.35 * (step + 1) / max(iterations, 1),
             f"iteration {step + 1} of {iterations}")
        scores = [sum(weight * value for weight, value in zip(beta, row)) for row in rows]
        probabilities = [_sigmoid(score) for score in scores]
        gradient = [sum(row[index] * (probability - value)
                        for row, probability, value in zip(rows, probabilities, values))
                    for index in range(width)]
        for index in range(1, width):
            gradient[index] += l2 * beta[index]
        if max(abs(value) for value in gradient) < tolerance:
            break

        hessian = [[0.0] * width for _ in range(width)]
        for row, probability in zip(rows, probabilities):
            weight = max(probability * (1.0 - probability), 1e-9)
            for i in range(width):
                if row[i] == 0.0:
                    continue
                for j in range(i, width):
                    hessian[i][j] += weight * row[i] * row[j]
        for i in range(width):
            for j in range(i):
                hessian[i][j] = hessian[j][i]
            if i:
                hessian[i][i] += l2

        step_direction = _solve(hessian, gradient)
        if step_direction is None:
            raise Refusal(RefusalCode.MISSING_SLOT,
                          "the logistic fit is singular — the features are collinear or a"
                          " feature separates the label perfectly",
                          hint="drop a feature, or add a small penalty (l2)")
        # A damped step: Newton can overshoot badly on separable data, and an overshoot is a
        # silent divergence rather than a fit. The cap is in standardised units.
        largest = max(abs(value) for value in step_direction)
        damp = min(1.0, 5.0 / largest) if largest > 5.0 else 1.0
        beta = [weight - damp * change for weight, change in zip(beta, step_direction)]
        inverse = _inverse(hessian)

    weights = [beta[index + 1] / deviations[index] for index in range(len(deviations))]
    intercept = beta[0] - sum(weight * mean for weight, mean in zip(weights, means))
    return [intercept] + weights, inverse, used, deviations


def _diagnostics(kind: str, design: list[list[float]], values: list[float],
                 predicted: list[float], *, dropped: int, total: int, hyper: dict,
                 holdout: tuple[int, float | None] | None, extra: dict | None = None,
                 usable: int | None = None) -> dict:
    payload = {
        # `n` is what was FITTED (the hold-out is not in it); `n_used` is everything with a
        # number in it, so a reader can see "46 fitted of 58 usable of 60 read".
        "n": len(values),
        "n_used": usable if usable is not None else len(values),
        "n_dropped": dropped,
        "n_total": total,
        "sample": hyper["sample"],
        "hyper": hyper,
    }
    if kind == "linear":
        payload["r2"] = str(_num(_r_squared(values, predicted) or 0.0))
        payload["residual"] = _residuals(values, predicted)
    else:
        correct = sum(1 for value, guess in zip(values, predicted) if (guess >= 0.5) == (value >= 0.5))
        payload["accuracy"] = str(_num(correct / len(values)))
        payload["residual"] = {"mean": str(_num(sum(a - b for a, b in zip(values, predicted))
                                               / len(values))),
                               "std": "0", "min": "0", "max": "0"}
    if holdout is not None:
        count, score = holdout
        payload["holdout"] = {"n": count,
                              "r2" if kind == "linear" else "accuracy":
                                  str(_num(score)) if score is not None else None}
    if kind == "logistic":
        # A perfectly separable fit drives the coefficients to infinity: accuracy 1.0 on the
        # sample and nothing to say about a new row. Saying so is the difference between a
        # model and a coincidence.
        extreme = [value for value in predicted if value < 1e-6 or value > 1 - 1e-6]
        if len(extreme) == len(predicted):
            payload["separated"] = True
    if extra:
        payload.update(extra)
    return payload


def fit(kind: str | None, rows: list[dict], features: list[str], label: str, *, hyper: dict,
        total: int, positive: str | None = None,
        report=None) -> tuple[Fitted, dict]:
    """Fit and certify. Returns the model and the verification the answer is published under.

    `kind` is what the caller ASKED for (or None). What the model actually is comes from the
    label's own values: a word with two states is a classification, a number with many values is
    a regression. An explicit kind is checked against that, never allowed to override it.
    """
    if kind is not None and kind not in KINDS:
        raise Refusal(RefusalCode.MISSING_SLOT, f"unknown model '{kind}'",
                      hint="linear or logistic")

    specs = build_encoding(rows, features)
    task, chosen_positive, label_task = infer_task(rows, label, kind, positive)
    reader = _label_reader(rows, label, task, chosen_positive)
    design, values, dropped = _encoded_pairs(rows, specs, label, reader)

    width = sum(len(spec.design) for spec in specs)

    # A column that is the same in every row has no slope to estimate: the normal equations are
    # singular. Saying "not enough rows" would be true but useless; naming the column is precise.
    constant = [name for index, name in enumerate(
                    [column for spec in specs for column in spec.design])
                if design and min(row[index] for row in design)
                == max(row[index] for row in design)]
    if constant:
        raise Refusal(RefusalCode.MISSING_SLOT,
                      "these never change in these rows, so they cannot be fitted: "
                      + ", ".join(constant),
                      hint="remove them, or loosen the filter so more than one value appears")

    if len(design) < max(width + 2, 5):
        raise Refusal(RefusalCode.NO_MATCH,
                      f"{len(design)} usable rows for {width} design columns is not enough to"
                      " fit anything",
                      hint=f"at least {width + 2} rows are needed, more is better")
    if task == "logistic":
        distinct = sorted({1.0 if value >= 0.5 else 0.0 for value in values})
        if len(distinct) < 2:
            raise Refusal(RefusalCode.NO_MATCH,
                          f"a logistic label needs two classes; '{label}' has one",
                          hint="pick a label with both outcomes present")

    _say(report, "preparing", 0.2, f"{len(design)} usable rows of {total}")
    train_index, test_index = _split(len(design), hyper["test_split"])
    train_x = [design[index] for index in train_index]
    train_y = [values[index] for index in train_index]

    _say(report, "solving", 0.4,
         f"{len(train_x)} training rows, {width} columns from {len(specs)} features")

    if task == "linear":
        weights, inverse, deviations = _ols(train_x, train_y, hyper["l2"])
        _say(report, "certifying", 0.75, "checking the normal equations")
        fitted = [sum(weight * value for weight, value in zip(weights[1:], row)) + weights[0]
                  for row in train_x]
        model = Fitted("linear", label, list(features), weights[0], weights[1:],
                       specs=specs, ranges=_ranges(design, specs), diagnostics={},
                       hyper=hyper, label_task=label_task,
                       standard_errors=_standard_errors(inverse, deviations, len(train_y),
                                                        train_y, fitted))
        holdout = None
        if test_index:
            test_predicted = [model.score(design[index]) for index in test_index]
            holdout = (len(test_index),
                       _r_squared([values[index] for index in test_index], test_predicted))
        model.diagnostics = _diagnostics("linear", train_x, train_y, fitted, dropped=dropped,
                                         total=total, hyper=hyper, holdout=holdout,
                                         usable=len(design))
        # The certificate is about the rows the model was SOLVED on. A held-out row is not
        # obliged to satisfy the normal equations, and requiring it would refuse every honest
        # fit that does not overfit — which is the opposite of the point.
        verification = _certify_linear(model, train_x, train_y)
        _say(report, "ready", 0.98, "the fit is certified")
        return model, verification

    weights, inverse, steps, _deviations = _irls(train_x, train_y, hyper["l2"],
                                                 hyper["iterations"], hyper["tolerance"],
                                                 report=report)
    model = Fitted("logistic", label, list(features), weights[0], weights[1:],
                   specs=specs, ranges=_ranges(design, specs), diagnostics={}, hyper=hyper,
                   label_task=label_task)
    fitted = [_sigmoid(model.score(row)) for row in train_x]
    holdout = None
    if test_index:
        correct = sum(1 for index in test_index
                      if (_sigmoid(model.score(design[index])) >= 0.5)
                      == (values[index] >= 0.5))
        holdout = (len(test_index), correct / len(test_index))
    model.diagnostics = _diagnostics("logistic", train_x, train_y, fitted, dropped=dropped,
                                     total=total, hyper=hyper, holdout=holdout,
                                     extra={"iterations": steps}, usable=len(design))
    _say(report, "certifying", 0.8, "checking the score equations")
    verification = _certify_logistic(model, train_x, train_y)
    _say(report, "ready", 0.98, "the fit is certified")
    return model, verification


def _ranges(design: list[list[float]], specs: list[FeatureSpec]) -> dict[str, dict[str, str]]:
    """The span each NUMERIC input covered while training.

    A category has no range: "EMEA" outside the trained data is an unknown category, which
    `encode` refuses by name. Only a number can be out of range, and only a number gets a range.
    """
    ranges: dict[str, dict[str, str]] = {}
    offset = 0
    for spec in specs:
        if spec.kind == "numeric":
            column = [row[offset] for row in design]
            ranges[spec.column] = {"min": str(_num(min(column))),
                                   "max": str(_num(max(column)))}
        offset += len(spec.design)
    return ranges


def _standard_errors(inverse: list[list[float]] | None, deviations: list[float],
                     count: int, values: list[float], predicted: list[float]
                     ) -> list[float] | None:
    """Classical OLS standard errors, from the same inverse the fit used.

    The inverse belongs to the STANDARDISED design, so each coefficient's error is divided by
    the feature's scale. Without that division a tight model reads as noise: a coefficient of
    3.01 with an error of 65 is nonsense when the feature is measured in thousands.
    """
    if inverse is None or count <= len(inverse) - 1:
        return None
    residual = sum((value - guess) ** 2 for value, guess in zip(values, predicted))
    degrees = max(count - len(inverse), 1)
    variance = residual / degrees
    return [math.sqrt(max(variance * inverse[index + 1][index + 1], 0.0)) / deviations[index]
            for index in range(len(inverse) - 1)]


# ── certificates ────────────────────────────────────────────────────────────────────────────

def _penalty_diagonal(deviations: list[float], penalty: float) -> list[float]:
    """`l2` as it lands in RAW units.

    The fitter standardises first and then penalises β in STANDARDISED space, which is the
    better-conditioned choice: coefficients become comparable across units. A check that solves
    in raw units therefore has to translate the penalty — λ shrinks s·β_raw, so the raw
    quadratic penalty is λ·s² per term — or it would be checking a different problem and
    refusing every honest ridge fit.
    """
    return [0.0] + [penalty * deviation ** 2 for deviation in deviations]


def _certify_linear(model: Fitted, design: list[list[float]], values: list[float]) -> dict:
    """TWO independent checks on the published coefficients.

    1. They are re-SOLVED here, in raw units, by a different route than the fitter took (which
       standardises first and solves there). Two implementations agreeing means the numbers are
       the optimum of the stated objective and not an artefact of one algorithm's rounding.
    2. Every feature is orthogonal to the residual — the defining property of a least-squares
       solution — up to whatever the penalty legitimately leaves behind (λ·s²·β).
    """
    width = len(model.features)
    with_intercept = [[1.0] + row for row in design]
    beta = [model.intercept] + list(model.coefficients)

    _scaled, _means, deviations = _standardise(design)
    penalty = float(model.hyper.get("l2") or 0.0)
    penalty_diagonal = _penalty_diagonal(deviations, penalty)

    system = _xtx(with_intercept)
    for index in range(1, len(system)):
        system[index][index] += penalty_diagonal[index]

    raw = _solve(system, _xty(with_intercept, values))
    drift = 0.0
    if raw is not None:
        scale = max([abs(value) for value in beta] + [1.0])
        drift = max(abs(a - b) for a, b in zip(raw, beta)) / scale
        if drift > _SOLUTION_TOLERANCE:
            raise Refusal(RefusalCode.VERIFICATION_FAILED,
                          f"the published coefficients are not the solution of their own rows"
                          f" (max drift {drift:.2e} against an independent solve)",
                          hint="refusing rather than publishing a fit that does not fit")

    gradient = [0.0] * (width + 1)
    for row, value in zip(with_intercept, values):
        gap = value - sum(weight * feature for weight, feature in zip(beta, row))
        for index in range(width + 1):
            gradient[index] += row[index] * gap

    for index in range(1, width + 1):
        gradient[index] -= penalty_diagonal[index] * beta[index]

    scale = max([1.0] + [abs(sum(row[index] * value
                                for row, value in zip(with_intercept, values)))
                         for index in range(width + 1)])
    worst = max(abs(value) for value in gradient) / scale
    if worst > _NORMAL_EQUATION_TOLERANCE:
        raise Refusal(RefusalCode.VERIFICATION_FAILED,
                      "the published coefficients do not solve their own rows"
                      f" (max |Xᵀr - λs²β| = {worst:.3e} of scale)",
                      hint="refusing rather than publishing a fit that does not fit")

    published = _r_squared(values, [model.score(row) for row in design])
    if published is None:
        raise Refusal(RefusalCode.NO_MATCH,
                      f"'{model.label}' is constant, so R² is undefined")
    solve_note = (f"re-solved independently, max drift {drift:.1e}" if raw is not None
                  else "singular raw system, orthogonality only")
    if penalty:
        solve_note += f" (ridge, λ={penalty:g})"
    return {
        "ok": True,
        "method": "model_fit_recompute",
        "detail": (f"{solve_note}; Xᵀ(y − Xβ) on {len(values)} rows: max {worst:.2e} of scale"
                   f" (≤ {_NORMAL_EQUATION_TOLERANCE:.0e}); R² {published:.6f} re-derived"
                   " from the residuals"),
        "expected": f"max drift ≤ {_SOLUTION_TOLERANCE:.0e}, max |Xᵀr| ≤"
                    f" {_NORMAL_EQUATION_TOLERANCE:.0e}",
    }


def _certify_logistic(model: Fitted, design: list[list[float]], values: list[float]) -> dict:
    """The score equations at the published β — the logistic analogue of the normal equations."""
    with_intercept = [[1.0] + row for row in design]
    beta = [model.intercept] + list(model.coefficients)

    _scaled, _means, deviations = _standardise(design)
    penalty = float(model.hyper.get("l2") or 0.0)
    penalty_diagonal = _penalty_diagonal(deviations, penalty)

    gradient = [0.0] * len(beta)
    for row, value in zip(with_intercept, values):
        probability = _sigmoid(sum(weight * feature for weight, feature in zip(beta, row)))
        for index in range(len(beta)):
            gradient[index] += row[index] * (probability - value)

    for index in range(1, len(gradient)):
        gradient[index] += penalty_diagonal[index] * beta[index]

    worst = max(abs(value) for value in gradient) / max(len(values), 1)
    if worst > _LOGISTIC_GRADIENT_TOLERANCE:
        raise Refusal(RefusalCode.VERIFICATION_FAILED,
                      "the published logistic coefficients are not at a stationary point"
                      f" (mean |∇| = {worst:.3e})",
                      hint="the fit did not converge; raise the iteration cap")
    probabilities = [_sigmoid(model.score(row)) for row in design]
    if any(not 0.0 <= value <= 1.0 for value in probabilities):
        raise Refusal(RefusalCode.VERIFICATION_FAILED,
                      "the model produced a probability outside [0, 1]")
    correct = sum(1 for value, guess in zip(values, probabilities)
                  if (guess >= 0.5) == (value >= 0.5))
    detail = (f"score equations recomputed on {len(values)} rows: mean |∇| {worst:.2e}"
              f" (≤ {_LOGISTIC_GRADIENT_TOLERANCE:.0e}); accuracy"
              f" {correct}/{len(values)} re-counted")
    if penalty:
        detail += f"; ridge λ={penalty:g} included in the gradient"
    return {
        "ok": True,
        "method": "model_fit_recompute",
        "detail": detail,
        "expected": f"mean |∇| ≤ {_LOGISTIC_GRADIENT_TOLERANCE:.0e}",
    }


def apply_model(model: Fitted, inputs: list[Any], *,
                model_ref: str | None = None) -> tuple[dict, dict]:
    """Predict, and certify the prediction against the coefficients that produced it.

    The inputs are encoded with the SAME specs the fit used — a category is matched by name
    against the categories seen in training, and an unknown one is refused by name rather than
    being silently mapped to the reference category.
    """
    design = model.encode(list(inputs))
    score = model.score(design)
    # The published number is re-derived in Decimal from the same coefficients, so the check
    # is on the arithmetic rather than on a second call to the same float routine.
    exact = Decimal(str(model.intercept))
    for weight, value in zip(model.coefficients, design):
        exact += Decimal(str(weight)) * Decimal(str(value))
    published = Decimal(str(score))
    if abs(exact - published) > Decimal("0.000001"):
        raise Refusal(RefusalCode.VERIFICATION_FAILED,
                      f"prediction {published} != recomputed {exact} from the same"
                      " coefficients")

    # Only a numeric input can be outside what the model saw; a category is either known or
    # refused above, so there is nothing "beyond the range" to flag.
    outside = []
    for spec, value in zip(model.specs, inputs):
        if spec.kind != "numeric" or spec.column not in model.ranges:
            continue
        number = _float(value)
        if number is None:
            continue
        if (number < float(model.ranges[spec.column]["min"])
                or number > float(model.ranges[spec.column]["max"])):
            outside.append(spec.column)
    payload = {
        "value": str(_num(published)),
        "kind": model.kind,
        "label": model.label,
        "features": list(model.features),
        "inputs": [str(value) if _float(value) is None else _short(value)
                   for value in inputs],
        "design": [name for name, value in zip(model.design, design) if value != 0.0],
        "score": str(_num(score)),
        "model_ref": model_ref,
        "trained_on": {"n": model.diagnostics.get("n"),
                       "r2": model.diagnostics.get("r2"),
                       "accuracy": model.diagnostics.get("accuracy")},
        "out_of_range": outside,
    }
    if model.kind == "logistic":
        probability = _sigmoid(score)
        payload["probability"] = str(_num(probability))
        payload["class"] = "1" if probability >= 0.5 else "0"

    verification = {
        "ok": True,
        "method": "model_apply_recompute",
        "detail": (f"the prediction is re-derived from {len(model.coefficients)} stored"
                   f" coefficients in decimal arithmetic (exact to 1e-6)"
                   + (f"; input outside the trained range: {', '.join(outside)}" if outside else "")),
        "expected": "dot product of the stored coefficients and the given inputs",
    }
    return payload, verification


def describe_caps() -> dict:
    """What the composer may offer: the kinds, the defaults, and the caps that bound them."""
    return {"kinds": list(KINDS), "caps": CAPS}
