# Adapted pure R4 numerical/feature module; canonical upload/Brain owns execution and authority.
"""B3 demand: candidate forecasters on one time-ordered holdout, served only if they win.

Candidates, all predicting next month's units for a product:
- baselines: last value (lag1); yearly seasonal naive (same month last year, used when the test
  slice mostly has 12 months of history); weekly seasonal naive (the last 4 whole weeks scaled to
  the month's length, so the weekday mix is kept);
- models: the existing least-squares model on lag1-3 + mean6 (regression.fit), and a small
  gradient-boosted tree model (LAD boosting) on the day and month lags, the item's own history
  level and the calendar.

Selection uses the calibration slice; the test slice only judges. A model is served only when its
test MAE beats EVERY supported baseline; otherwise the baseline that was best on calibration is
served with fallback_used. No sklearn/lightgbm/xgboost in the gateway venv, so the trees are
built here on numpy (already installed): fixed bins, no sampling, ties to the lowest index, so
the same rows always give the same model.
"""
from __future__ import annotations


import numpy as np

from . import predictive_learning as learn
from .predictive_common import dec

RECIPE = "demand-candidates-v1"
GBM = {"rounds": 150, "rate": 0.1, "depth": 3, "min_leaf": 40, "bins": 32}
SEASONAL_MIN_SHARE = 0.9          # yearly naive only when 90 % of test rows have lag12
MISSING = -1.0                    # lag12 before a year of history; quantities are never < 0


# ── gradient-boosted trees (least absolute deviation) ───────────────────────────────────────

def _matrix(rows: list[dict], features: list[str]) -> np.ndarray:
    return np.array([[MISSING if row.get(f) is None else float(row[f]) for f in features]
                     for row in rows], dtype=np.float64)


def _edges(x: np.ndarray, bins: int) -> list[list[float]]:
    out = []
    for column in x.T:
        cuts = np.unique(np.quantile(column, np.linspace(0, 1, bins + 1)[1:-1]))
        out.append([float(c) for c in cuts])
    return out


def _bin(x: np.ndarray, edges: list[list[float]]) -> np.ndarray:
    return np.stack([np.searchsorted(np.array(e), x[:, j], side="right")
                     for j, e in enumerate(edges)], axis=1) if edges else np.zeros((len(x), 0), int)


def _tree(codes: np.ndarray, gradient: np.ndarray, residual: np.ndarray, depth: int,
          min_leaf: int, width: int) -> list[list]:
    """One regression tree on the gradient signs; leaves hold the median residual."""
    nodes = [[-1, 0, -1, -1, 0.0]]                     # feature, bin, left, right, value
    frontier = [(0, np.arange(len(gradient)))]
    for _ in range(depth):
        nxt = []
        for node, idx in frontier:
            best = None
            if len(idx) >= 2 * min_leaf:
                g, total, n = gradient[idx], gradient[idx].sum(), len(idx)
                for f in range(codes.shape[1]):
                    sums = np.bincount(codes[idx, f], weights=g, minlength=width)
                    counts = np.bincount(codes[idx, f], minlength=width)
                    left_s, left_n = np.cumsum(sums)[:-1], np.cumsum(counts)[:-1]
                    ok = (left_n >= min_leaf) & (n - left_n >= min_leaf)
                    if not ok.any():
                        continue
                    with np.errstate(divide="ignore", invalid="ignore"):
                        gain = left_s ** 2 / left_n + (total - left_s) ** 2 / (n - left_n) \
                            - total ** 2 / n
                    gain = np.where(ok, gain, -np.inf)
                    b = int(np.argmax(gain))
                    if gain[b] > 1e-12 and (best is None or gain[b] > best[0] + 1e-12):
                        best = (float(gain[b]), f, b)
            if best is None:
                nodes[node][4] = float(np.median(residual[idx]))
                continue
            _, f, b = best
            go_left = codes[idx, f] <= b
            left, right = len(nodes), len(nodes) + 1
            nodes[node][:4] = [f, b, left, right]
            nodes += [[-1, 0, -1, -1, 0.0], [-1, 0, -1, -1, 0.0]]
            nxt += [(left, idx[go_left]), (right, idx[~go_left])]
        frontier = nxt
    for node, idx in frontier:
        nodes[node][4] = float(np.median(residual[idx]))
    return nodes


def _apply(tree: list[list], codes: np.ndarray) -> np.ndarray:
    feat = np.array([n[0] for n in tree]); cut = np.array([n[1] for n in tree])
    left = np.array([n[2] for n in tree]); right = np.array([n[3] for n in tree])
    value = np.array([n[4] for n in tree])
    node = np.zeros(len(codes), dtype=int)
    rows = np.arange(len(codes))
    for _ in range(GBM["depth"] + 1):
        f = feat[node]
        inner = f >= 0
        if not inner.any():
            break
        x = codes[rows, np.where(inner, f, 0)]
        node = np.where(inner, np.where(x <= cut[node], left[node], right[node]), node)
    return value[node]


def gbm_fit(rows: list[dict], features: list[str]) -> dict:
    x, y = _matrix(rows, features), np.array([row["y"] for row in rows], dtype=np.float64)
    edges = _edges(x, GBM["bins"])
    codes = _bin(x, edges)
    width = GBM["bins"] + 1
    start = float(np.median(y))
    fitted = np.full(len(y), start)
    trees, gain = [], np.zeros(len(features))
    for _ in range(GBM["rounds"]):
        residual = y - fitted
        tree = _tree(codes, np.sign(residual), residual, GBM["depth"], GBM["min_leaf"], width)
        for node in tree:
            node[4] *= GBM["rate"]
            if node[0] >= 0:
                gain[node[0]] += 1
        trees.append(tree)
        fitted = fitted + _apply(tree, codes)
    share = gain / gain.sum() if gain.sum() else gain
    return {"features": features, "edges": edges, "start": start, "trees": trees,
            "importance": {f: round(float(v), 6) for f, v in zip(features, share)},
            "params": dict(GBM)}


def gbm_predict(model: dict, rows: list[dict]) -> np.ndarray:
    codes = _bin(_matrix(rows, model["features"]), model["edges"])
    out = np.full(len(rows), model["start"])
    for tree in model["trees"]:
        out = out + _apply(tree, codes)
    return np.maximum(out, 0.0)


# ── candidates ──────────────────────────────────────────────────────────────────────────────

def naive(kind: str, row: dict) -> float:
    if kind == "seasonal_yearly":
        return row["lag12"] if row.get("lag12") is not None else row["lag1"]
    if kind == "seasonal_weekly":
        return row["rate28"]
    return row["lag1"]


def _scale(row: dict) -> float:
    return max(float(row["mean6"]), 1.0)


def train(rows: list[dict], linear_features: list[str], gbm_features: list[str],
          minimums: dict, counts: dict) -> dict:
    train_rows, calib, test = learn.time_split(rows)
    counts = dict(counts, train=len(train_rows), calibration=len(calib), test=len(test))
    learn.require(counts, minimums)
    fit_rows = learn.thin(train_rows, learn.MAX_FIT_ROWS)
    calib, test = learn.thin(calib, learn.MAX_SCORE_ROWS), learn.thin(test, learn.MAX_SCORE_ROWS)
    if len(fit_rows) < counts["train"] or len(test) < counts["test"]:
        counts.update(train_fitted=len(fit_rows), calibration_sampled=len(calib),
                      test_sampled=len(test))
    features, constant = learn.varying(fit_rows, linear_features)
    linear, verification = learn._fit("linear", fit_rows, features, l2=0.0)
    booster = gbm_fit(fit_rows, gbm_features)

    def linear_points(part):
        return [max(v, 0.0) if (v := learn._score(linear, row)) is not None else row["lag1"]
                for row in part]

    yearly_share = sum(1 for row in test if row.get("lag12") is not None) / max(len(test), 1)
    kinds = ["last_value", "seasonal_weekly"] + \
        (["seasonal_yearly"] if yearly_share >= SEASONAL_MIN_SHARE else [])
    points = {}
    for name, part in (("calibration", calib), ("test", test)):
        points[name] = {kind: [naive(kind, row) for row in part] for kind in kinds}
        points[name]["linear"] = linear_points(part)
        points[name]["gbm"] = [float(v) for v in gbm_predict(booster, part)]
    actual = {"calibration": [row["y"] for row in calib], "test": [row["y"] for row in test]}
    table = []
    for kind in kinds + ["linear", "gbm"]:
        entry = {"name": kind, "kind": "baseline" if kind in kinds else "model"}
        for name in ("calibration", "test"):
            entry[f"{name}_mae"] = learn.mae(actual[name], points[name][kind])
            entry[f"{name}_mape"], _zeros = learn.mape(actual[name], points[name][kind])
        table.append(entry)
    baselines = [e for e in table if e["kind"] == "baseline"]
    best_model = min((e for e in table if e["kind"] == "model"),
                     key=lambda e: (e["calibration_mae"], e["name"]))
    best_baseline = min(baselines, key=lambda e: (e["calibration_mae"], e["name"]))
    strongest = min(e["test_mae"] for e in baselines)
    beats = best_model["test_mae"] < strongest
    served = best_model if beats else best_baseline

    # adaptive conformal band of the served candidate (learn.aci_band), relative to the
    # product's recent level; a month's outcome is known before the next month is predicted
    in_time = [(y - p) / _scale(row) for y, p, row in
               zip(actual["calibration"], points["calibration"][served["name"]], calib)]
    guesses = points["test"][served["name"]]
    band = learn.aci_band([learn.events(row, r, _scale(row)) for r, row in zip(in_time, calib)],
                          [learn.events(row, (y - p) / _scale(row), _scale(row))
                           for y, p, row in zip(actual["test"], guesses, test)])
    residuals = sorted(in_time)
    _, zeros = learn.mape(actual["test"], guesses)
    strongest_entry = min(baselines, key=lambda e: (e["test_mae"], e["name"]))
    metrics = [
        {"name": "mae", "value": dec(best_model["test_mae"], 4), "baseline": dec(strongest, 4),
         "model": best_model["name"], "baseline_kind": strongest_entry["name"]},
        {"name": "mape", "value": dec(best_model["test_mape"], 4),
         "baseline": dec(strongest_entry["test_mape"], 4), "excluded_zero_actuals": str(zeros)},
        {"name": "interval_80_coverage", "value": learn.served_coverage(band),
         "baseline": "0.8000"},
    ]
    return {"task": "regression", "recipe": RECIPE, "fitted": linear.to_payload(),
            "verification": verification, "gbm": booster, "served": served["name"],
            "candidates": [{"name": e["name"], "kind": e["kind"],
                            "calibration_mae": dec(e["calibration_mae"], 4),
                            "test_mae": dec(e["test_mae"], 4),
                            "calibration_mape": dec(e["calibration_mape"], 4),
                            "test_mape": dec(e["test_mape"], 4)} for e in table],
            "seasonal_yearly_share": dec(yearly_share, 4),
            "calibration": dict(learn.band_fields(band), residuals=residuals, scale="mean6"),
            "baseline": {"kind": best_baseline["name"],
                         "train_mean": sum(r["y"] for r in train_rows) / len(train_rows)},
            "design_means": learn.design_means(linear, fit_rows), "metrics": metrics,
            "beats_baseline": beats, "counts": counts, "constant_features": constant}


def point(artifact: dict, model, row: dict) -> tuple[float, list[dict]]:
    """One forecast with the served candidate and its codes-only explanation."""
    served = artifact.get("served", "linear")
    if served == "gbm":
        value = float(gbm_predict(artifact["gbm"], [row])[0])
        top = sorted(artifact["gbm"]["importance"].items(), key=lambda kv: (-kv[1], kv[0]))[:3]
        return value, [{"code": "GBM_FEATURE_IMPORTANCE",
                        "params": {"feature": f, "importance": dec(w, 4),
                                   "value": dec(row.get(f), 4) if row.get(f) is not None else None}}
                       for f, w in top]
    if served == "linear":
        scored = learn.score_row(model, row)
        return max(scored[0], 0.0), learn.explain(model, scored[1], artifact["design_means"],
                                                  row, "units")
    return naive(served, row), [{"code": "BASELINE_SERVED", "params": {"baseline": served}}]
