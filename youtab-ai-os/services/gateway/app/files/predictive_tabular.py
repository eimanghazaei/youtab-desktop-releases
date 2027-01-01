# Adapted pure R4 numerical/feature module; canonical upload/Brain owns execution and authority.
"""Labelled tables (one row per entity, a label column, any other columns as features).

Telco churn, UCI credit default or a labelled fraud export look like this. regression.py caps a
model at 8 features and 32 design columns, which is right for a model a person can read, so the
features are chosen on the TRAINING slice only (no peek at calibration or test), by forward
selection on adjusted R squared with a collinearity guard, while the design still fits. Rare levels fold into OTHER and missing values into UNKNOWN (category)
or the training median (number); both are stored so live rows get the same treatment.
"""
from __future__ import annotations

import hashlib
from datetime import date
from typing import Any

from . import predictive_learning as learn
from .predictive_common import PredictiveRefusal, to_date, to_decimal

MAX_FEATURES = 8
MAX_DESIGN = 32
MIN_LEVEL = 8           # a level seen on fewer training rows than this becomes OTHER
MAX_LEVELS = 12         # per category, so one column cannot eat the whole design
SELECT_ROWS = 5000      # forward selection runs on a systematic sample of the training slice

POSITIVE_WORDS = {"1", "yes", "true", "y", "ja", "churn", "churned", "fraud", "default", "late",
                  "bad", "positive", "بله"}


def _number(value: Any) -> float | None:
    number = to_decimal(value)
    return None if number is None else float(number)


def positive_of(values: list[str]) -> str:
    distinct = sorted({v for v in values if v is not None})
    named = [v for v in distinct if v.strip().lower() in POSITIVE_WORDS]
    return named[0] if named else distinct[-1]


def build(rows: list[dict], task: str, as_of: date) -> dict:
    """Mapped rows -> labelled and live rows. Keys: entity_id, label, time, f:<column>."""
    features = sorted(key[2:] for key in (rows[0] if rows else {}) if key.startswith("f:"))
    has_time = bool(rows) and "time" in rows[0]
    positive = None
    if task == "classification":
        positive = positive_of([str(r["label"]).strip() for r in rows if r.get("label") is not None])
    labelled, live, future, unlabeled_bad, no_time = [], [], 0, 0, 0
    seen: dict[str, int] = {}
    for row in rows:
        stamp = row.get("time") if has_time else None
        if has_time:
            day = to_date(stamp) if not isinstance(stamp, (int, float)) and to_decimal(stamp) is None \
                else None
            if day is not None and day > as_of:
                future += 1
                continue
            t = day if day is not None else _number(stamp)
            if t is None:
                no_time += 1                    # cannot be placed in time, so not used
                continue
        else:
            t = None
        entity = row.get("entity_id")
        if entity is None:
            # No key column: name the row by its content, numbered among identical rows.
            digest = hashlib.sha256(repr(sorted((k, str(v)) for k, v in row.items())).encode()
                                    ).hexdigest()[:12]
            seen[digest] = seen.get(digest, 0) + 1
            entity = f"row-{digest}-{seen[digest]}"
        entity = str(entity).strip()
        out = {"_entity": entity, "_id": entity,
               # Without a time column the split is a fixed hash order: honest, but not "future".
               "_t": t if t is not None else hashlib.sha256(entity.encode()).hexdigest()[:12]}
        for name in features:
            value = row.get(f"f:{name}")
            out[f"f:{name}"] = value
        label = row.get("label")
        if label is None or str(label).strip() == "":
            live.append(out)
            continue
        if task == "classification":
            out["y"] = 1.0 if str(label).strip() == positive else 0.0
        else:
            number = _number(label)
            if number is None:
                unlabeled_bad += 1
                continue
            out["y"] = number
        labelled.append(out)
    counts = {"rows": len(rows), "labelled": len(labelled), "live": len(live),
              "after_as_of": future, "label_unparseable": unlabeled_bad, "no_time": no_time}
    return {"labelled": labelled, "live": live, "candidates": features, "counts": counts,
            "positive": positive, "split": "time" if has_time else "hash"}


# ── feature preparation, learned on the training slice ─────────────────────────────────────

def _is_numeric(values: list) -> bool:
    present = [v for v in values if v is not None and str(v).strip() != ""]
    if not present:
        return False
    parsed = sum(1 for v in present if _number(v) is not None)
    return parsed / len(present) > 0.95


def _candidate(name: str, train: list[dict]) -> tuple[dict, list[list[float]]] | None:
    """How a column would be encoded, and its centred design columns on the training rows."""
    values = [row.get(f"f:{name}") for row in train]
    if _is_numeric(values):
        numbers = [_number(v) for v in values]
        present = sorted(v for v in numbers if v is not None)
        if len(set(present)) < 2:
            return None
        median = present[len(present) // 2]
        column = [median if v is None else v for v in numbers]
        return {"kind": "numeric", "median": median}, [column]
    texts = ["UNKNOWN" if v is None or str(v).strip() == "" else str(v).strip() for v in values]
    freq: dict[str, int] = {}
    for t in texts:
        freq[t] = freq.get(t, 0) + 1
    keep = sorted((t for t, c in freq.items() if c >= MIN_LEVEL), key=lambda t: (-freq[t], t))[:MAX_LEVELS]
    groups = [t if t in keep else "OTHER" for t in texts]
    levels = sorted(set(groups))
    if len(levels) < 2:
        return None
    # regression.py drops one level as the reference; the most common one here, for a stable fit
    reference = max(levels, key=lambda t: (groups.count(t), t))
    columns = [[1.0 if g == level else 0.0 for g in groups] for level in levels if level != reference]
    return {"kind": "category", "levels": sorted(keep)}, columns


def _centre(column: list[float]) -> list[float]:
    mean = sum(column) / len(column)
    return [v - mean for v in column]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _minus(column: list[float], weight: float, q: list[float]) -> list[float]:
    return [x - weight * y for x, y in zip(column, q)]


def _own_basis(columns: list[list[float]], norms: list[float]) -> list[list[float]] | None:
    """Orthonormalise a candidate's columns (already free of the chosen design) among
    themselves. None when any column is (nearly) explained by the chosen design or by its own
    siblings: regression.py would refuse that design as collinear."""
    out = []
    for column, norm0 in zip(columns, norms):
        v = column
        for q in out:
            weight = _dot(v, q)                # once per projection, not once per element
            v = [x - weight * y for x, y in zip(v, q)]
        norm = _dot(v, v)
        if norm0 <= 0 or norm < 1e-6 * norm0:
            return None
        scale = norm ** 0.5
        out.append([x / scale for x in v])
    return out


def prepare(train: list[dict], candidates: list[str]) -> dict:
    """Forward selection on the training rows: each step adds the column that most raises the
    adjusted R squared of a least-squares fit (a linear-probability fit for a classifier), skipping
    any column that is collinear with those already in. Stops when nothing helps any more.
    Candidates are kept orthogonal to the chosen design as it grows, so a step costs one
    projection per candidate, not a re-orthogonalisation against everything chosen so far."""
    binary = all(row["y"] in (0.0, 1.0) for row in train)
    sample = learn.thin(train, SELECT_ROWS, keep_positive=binary)
    n = len(sample)
    y = _centre([row["y"] for row in sample])
    total = _dot(y, y)
    if total <= 0 or n < 10:
        raise PredictiveRefusal("INSUFFICIENT_DATA", "NO_INFORMATIVE_FEATURE",
                                counts={"train": len(train), "candidates": len(candidates)})
    pool: dict[str, list] = {}
    for name in candidates:
        built = _candidate(name, sample)
        if built is not None:
            columns = [_centre(column) for column in built[1]]
            pool[name] = [built[0], columns, [_dot(c, c) for c in columns]]
    width, residual, chosen, best_adj = 0, y[:], {}, 0.0
    while len(chosen) < MAX_FEATURES:
        best = None
        for name in sorted(pool):
            spec, columns, norms = pool[name]
            if width + len(columns) > MAX_DESIGN or width + len(columns) >= n - 2:
                continue
            new = _own_basis(columns, norms)
            if new is None:
                continue
            gain = sum(_dot(q, residual) ** 2 for q in new)
            r2 = 1 - (_dot(residual, residual) - gain) / total
            p = width + len(new)
            adjusted = 1 - (1 - r2) * (n - 1) / (n - p - 1)
            if best is None or adjusted > best[0] + 1e-12:
                best = (adjusted, name, new)
        if best is None or best[0] <= best_adj + 1e-4:
            break
        adjusted, name, new = best
        for q in new:
            coefficient = _dot(q, residual)
            residual = [r - coefficient * x for r, x in zip(residual, q)]
        width += len(new)
        chosen[name] = dict(pool.pop(name)[0], strength=round(adjusted - best_adj, 6))
        best_adj = adjusted
        for entry in pool.values():
            for q in new:
                entry[1] = [_minus(column, _dot(column, q), q) for column in entry[1]]
    if not chosen:
        raise PredictiveRefusal("INSUFFICIENT_DATA", "NO_INFORMATIVE_FEATURE",
                                counts={"train": len(train), "candidates": len(candidates)})
    return chosen


def encode(row: dict, prepared: dict) -> dict:
    out = {key: row[key] for key in ("_entity", "_id", "_t", "_label_t", "y") if key in row}
    for name, spec in prepared.items():
        value = row.get(f"f:{name}")
        if spec["kind"] == "numeric":
            number = _number(value)
            out[name] = spec["median"] if number is None else number
        else:
            text = "UNKNOWN" if value is None or str(value).strip() == "" else str(value).strip()
            # "=" marks a category level, so codes like "1" or "40" stay categories and
            # regression.py does not see a column that mixes numbers and text.
            out[name] = "=" + (text if text in spec["levels"] else "OTHER")
    return out


#: used when the model's own minimums describe another task: the semantic fraud model is an
#: unsupervised score over invoices, a labelled fraud table is a classifier.
MINIMUMS = {"classification": {"labelled": 200, "train_positive": 20, "train_negative": 20},
            "regression": {"labelled": 100, "calibration": 15, "test": 15}}


def minimums_for(spec: dict, task: str) -> dict:
    return spec["minimums"] if spec["task"] == task else MINIMUMS[task]


def train(built: dict, task: str, minimums: dict) -> dict:
    """Pick features on the train slice, then the normal B7 recipe (learn.train_*)."""
    labelled = built["labelled"]
    learn.require(built["counts"], {"labelled": minimums.get("labelled", 0)})
    train_rows, _, _ = learn.time_split(labelled)
    prepared = prepare(train_rows, built["candidates"])
    rows = [encode(row, prepared) for row in labelled]
    features = sorted(prepared)
    if task == "classification":
        trained = learn.train_classifier(rows, features, minimums, dict(built["counts"]))
    else:
        mean = _train_mean(rows)
        trained = learn.train_regressor(rows, features, minimums, dict(built["counts"]),
                                        lambda _row, _part: mean, "train_mean", floor=None)
    trained["prepared"] = prepared
    trained["positive_label"] = built["positive"]
    trained["split"] = built["split"]
    return trained


def _train_mean(rows: list[dict]) -> float:
    """The naive baseline: the mean label of the training slice, computed once."""
    train_rows, _, _ = learn.time_split(rows)
    return sum(row["y"] for row in train_rows) / len(train_rows)
