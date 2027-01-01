# Adapted pure R4 numerical/feature module; canonical upload/Brain owns execution and authority.
"""Tuned tabular regression: ridge, boosted trees or the naive mean, log target or not, chosen per
target by an inner cross-validation on the training rows only. numpy only, deterministic.

The recipe follows the owner study (analysis\\30_train_final.py, read as text) and is generic:
- encoding, fitted on the rows it trains on: numeric features -> median impute + standardise;
  categorical features -> one-hot of the levels seen on >= MIN_FREQUENCY of the rows, rarer
  levels pooled into one '<infrequent>' column, an unseen level -> all zeros; a missing answer is
  its own level;
- ridge: L2 on the encoded columns, alpha from ALPHAS by exact leave-one-out on the rows it is
  fitted on (what RidgeCV does), so the alpha never sees a held-out row;
- trees: least-squares gradient boosting on binned columns (depth 3, rate 0.05, <= 300 rounds,
  min 8 rows a leaf, L2 1.0 on the leaf values, early stop on a fixed 15 % validation slice);
- candidates naive / ridge / ridge_log / gbm / gbm_log / blend (mean of ridge and gbm): each is
  scored on INNER_FOLDS folds of the training rows (the encoder refitted inside every fold);
- the served model is the convex combination of the base candidates (naive, ridge, ridge_log,
  gbm, gbm_log; weights >= 0, summing to 1) with the lowest pooled squared error on those inner
  out-of-fold predictions, found exactly by enumerating the subsets (ties: fewer candidates,
  then CANDIDATES order). A weight of 1 on one candidate is a plain pick (e.g. gbm wins outright).
Predictions are floored at `floor` (hours are never negative).
"""
from __future__ import annotations

import math

import numpy as np

RECIPE = "tuned-regression-v2"
MIN_FREQUENCY = 0.02
NUMERIC_SHARE = 0.95
MISSING = "__missing__"
INFREQUENT = "<infrequent>"
ALPHAS = [float(a) for a in np.logspace(-1, 4, 30)]
GBM = {"max_iter": 300, "rate": 0.05, "depth": 3, "min_leaf": 8, "l2": 1.0, "max_bins": 255,
       "validation_fraction": 0.15, "patience": 10, "tol": 1e-7, "seed": 0}
INNER_FOLDS = 5
INNER_SEED = 1
CANDIDATES = ["naive", "ridge", "ridge_log", "gbm", "gbm_log", "blend"]
BASE = ["naive", "ridge", "ridge_log", "gbm", "gbm_log"]
MIN_INNER_ROWS = 25


def _float(value) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(str(value).strip().replace(",", ".")) if isinstance(value, str) else float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _present(value) -> bool:
    return value is not None and str(value).strip() != ""


def folds(n: int, k: int = INNER_FOLDS, seed: int = INNER_SEED) -> list[np.ndarray]:
    """KFold(k, shuffle=True, random_state=seed) as sklearn builds it."""
    idx = np.arange(n)
    np.random.RandomState(seed).shuffle(idx)
    sizes = np.full(k, n // k)
    sizes[: n % k] += 1
    out, start = [], 0
    for size in sizes:
        out.append(idx[start:start + size])
        start += size
    return out


def split_features(rows: list[dict], candidates: list[str], min_present: int) -> tuple[list, list]:
    """Numeric when > 95 % of the answers parse as numbers; kept with >= min_present answers
    (numeric) and more than one distinct value (a missing categorical answer counts as a level)."""
    num, cat = [], []
    for key in candidates:
        values = [row.get(key) for row in rows]
        present = [v for v in values if _present(v)]
        if not present:
            continue
        if sum(1 for v in present if _float(v) is not None) / len(present) > NUMERIC_SHARE:
            nums = [x for x in (_float(v) for v in values) if x is not None]
            if len(nums) >= min_present and len(set(nums)) > 1:
                num.append(key)
        else:
            levels = {str(v).strip() if _present(v) else MISSING for v in values}
            if len(levels) > 1:
                cat.append(key)
    return num, cat


# ── encoding ────────────────────────────────────────────────────────────────────────────────

def _level(value) -> str:
    return str(value).strip() if _present(value) else MISSING


def fit_encoder(rows: list[dict], num: list[str], cat: list[str]) -> dict:
    n = len(rows)
    numeric = []
    for key in num:
        vals = np.array([v for v in (_float(r.get(key)) for r in rows) if v is not None])
        median = float(np.median(vals)) if len(vals) else 0.0
        filled = np.array([median if v is None else v for v in (_float(r.get(key)) for r in rows)])
        mean, std = float(filled.mean()), float(filled.std())
        numeric.append({"key": key, "median": median, "mean": mean, "scale": std if std > 0 else 1.0})
    categorical = []
    for key in cat:
        counts: dict[str, int] = {}
        for r in rows:
            counts[_level(r.get(key))] = counts.get(_level(r.get(key)), 0) + 1
        frequent = sorted(v for v, c in counts.items() if c >= MIN_FREQUENCY * n)
        rare = sorted(v for v, c in counts.items() if c < MIN_FREQUENCY * n)
        categorical.append({"key": key, "levels": frequent, "rare": rare})
    columns = [e["key"] for e in numeric]
    sources = list(columns)
    for e in categorical:
        columns += [f"{e['key']}={v}" for v in e["levels"]] + ([f"{e['key']}={INFREQUENT}"] if e["rare"] else [])
        sources += [e["key"]] * (len(e["levels"]) + (1 if e["rare"] else 0))
    return {"numeric": numeric, "categorical": categorical, "columns": columns, "sources": sources}


def encode(enc: dict, rows: list[dict]) -> np.ndarray:
    out = np.zeros((len(rows), len(enc["columns"])))
    for i, r in enumerate(rows):
        j = 0
        for e in enc["numeric"]:
            v = _float(r.get(e["key"]))
            out[i, j] = ((e["median"] if v is None else v) - e["mean"]) / e["scale"]
            j += 1
        for e in enc["categorical"]:
            level = _level(r.get(e["key"]))
            width = len(e["levels"]) + (1 if e["rare"] else 0)
            if level in e["levels"]:
                out[i, j + e["levels"].index(level)] = 1.0
            elif e["rare"] and level in e["rare"]:
                out[i, j + width - 1] = 1.0             # seen but rare -> the pooled column
            j += width                                  # unseen -> all zeros
    return out


# ── ridge with leave-one-out alpha ──────────────────────────────────────────────────────────

def ridge_fit(x: np.ndarray, y: np.ndarray, alphas: list[float] = ALPHAS) -> dict:
    n = len(y)
    xm, ym = x.mean(axis=0), float(y.mean())
    if x.shape[1] == 0:
        return {"alpha": None, "coef": [], "intercept": ym}
    u, s, vt = np.linalg.svd(x - xm, full_matrices=False)
    s2, uty = s ** 2, u.T @ (y - ym)
    best = None
    for a in alphas:
        f = s2 / (s2 + a)
        h = (u ** 2) @ f + 1.0 / n
        e = ((y - ym) - u @ (f * uty)) / np.maximum(1.0 - h, 1e-12)
        mse = float((e ** 2).mean())
        if best is None or mse < best[0] - 1e-15:
            best = (mse, a)
    a = best[1]
    coef = vt.T @ (s / (s2 + a) * uty)
    return {"alpha": a, "coef": [float(c) for c in coef], "intercept": float(ym - xm @ coef)}


def ridge_predict(model: dict, x: np.ndarray) -> np.ndarray:
    if not model["coef"]:
        return np.full(len(x), model["intercept"])
    return x @ np.array(model["coef"]) + model["intercept"]


# ── least-squares boosted trees ─────────────────────────────────────────────────────────────

def _cuts(x: np.ndarray, max_bins: int) -> list[list[float]]:
    out = []
    for col in x.T:
        distinct = np.unique(col)
        if len(distinct) <= max_bins:
            cuts = (distinct[:-1] + distinct[1:]) / 2.0
        else:
            q = np.percentile(col, np.linspace(0, 100, max_bins + 1)[1:-1], method="midpoint")
            cuts = np.unique(q)
        out.append([float(c) for c in cuts])
    return out


def _codes(x: np.ndarray, cuts: list[list[float]]) -> np.ndarray:
    if not cuts:
        return np.zeros((len(x), 0), dtype=np.int64)
    return np.stack([np.searchsorted(np.array(c), x[:, j], side="left")
                     for j, c in enumerate(cuts)], axis=1).astype(np.int64)


def _grow(flat: np.ndarray, p: int, width: int, residual: np.ndarray, params: dict) -> list[list]:
    nodes = [[-1, 0, -1, -1, 0.0]]                     # feature, bin, left, right, value
    frontier = [(0, np.arange(len(residual)))]
    l2, min_leaf = params["l2"], params["min_leaf"]
    for _ in range(params["depth"]):
        nxt = []
        for node, idx in frontier:
            best = None
            n = len(idx)
            if n >= 2 * min_leaf and p:
                r = residual[idx]
                total = float(r.sum())
                cells = flat[idx].ravel()
                sums = np.bincount(cells, weights=np.repeat(r, p), minlength=p * width).reshape(p, width)
                cnts = np.bincount(cells, minlength=p * width).reshape(p, width)
                ls, ln = np.cumsum(sums, axis=1)[:, :-1], np.cumsum(cnts, axis=1)[:, :-1]
                ok = (ln >= min_leaf) & (n - ln >= min_leaf)
                if ok.any():
                    gain = ls ** 2 / (ln + l2) + (total - ls) ** 2 / (n - ln + l2) - total ** 2 / (n + l2)
                    gain = np.where(ok, gain, -np.inf)
                    k = int(np.argmax(gain))
                    if gain.flat[k] > 1e-12:
                        best = (k // (width - 1), k % (width - 1))
            if best is None:
                nodes[node][4] = float(residual[idx].sum() / (n + l2))
                continue
            f, b = best
            go_left = (flat[idx, f] - f * width) <= b
            left, right = len(nodes), len(nodes) + 1
            nodes[node][:4] = [int(f), int(b), left, right]
            nodes += [[-1, 0, -1, -1, 0.0], [-1, 0, -1, -1, 0.0]]
            nxt += [(left, idx[go_left]), (right, idx[~go_left])]
        frontier = nxt
    for node, idx in frontier:
        nodes[node][4] = float(residual[idx].sum() / (len(idx) + l2))
    for node in nodes:
        node[4] *= params["rate"]
    return nodes


def _apply(tree: list[list], codes: np.ndarray, depth: int) -> np.ndarray:
    feat = np.array([t[0] for t in tree]); cut = np.array([t[1] for t in tree])
    left = np.array([t[2] for t in tree]); right = np.array([t[3] for t in tree])
    value = np.array([t[4] for t in tree])
    node = np.zeros(len(codes), dtype=int)
    rows = np.arange(len(codes))
    for _ in range(depth + 1):
        f = feat[node]
        inner = f >= 0
        if not inner.any():
            break
        x = codes[rows, np.where(inner, f, 0)] if codes.shape[1] else np.zeros(len(codes), int)
        node = np.where(inner, np.where(x <= cut[node], left[node], right[node]), node)
    return value[node]


def gbm_fit(x: np.ndarray, y: np.ndarray, params: dict = GBM) -> dict:
    n = len(y)
    order = np.random.RandomState(params["seed"]).permutation(n)
    n_val = int(math.ceil(params["validation_fraction"] * n)) if n >= 20 else 0
    val, fit = order[:n_val], order[n_val:]
    cuts = _cuts(x[fit], params["max_bins"])
    codes = _codes(x, cuts)
    p = codes.shape[1]
    width = max([len(c) for c in cuts] + [0]) + 1
    flat = codes + (np.arange(p) * width)[None, :]
    start = float(y[fit].mean())
    pred = np.full(n, start)
    trees, losses = [], [float(((y[val] - pred[val]) ** 2).mean())] if n_val else []
    importance = np.zeros(p)
    for _ in range(params["max_iter"]):
        residual = y[fit] - pred[fit]
        tree = _grow(flat[fit], p, width, residual, params)
        trees.append(tree)
        for t in tree:
            if t[0] >= 0:
                importance[t[0]] += 1
        pred = pred + _apply(tree, codes, params["depth"])
        if n_val:
            losses.append(float(((y[val] - pred[val]) ** 2).mean()))
            if len(losses) > params["patience"]:
                ref = losses[-(params["patience"] + 1)]
                if all(v > ref - params["tol"] for v in losses[-params["patience"]:]):
                    break
    share = importance / importance.sum() if importance.sum() else importance
    return {"cuts": cuts, "start": start, "trees": trees, "depth": params["depth"],
            "rounds": len(trees), "importance": [float(v) for v in share]}


def gbm_predict(model: dict, x: np.ndarray) -> np.ndarray:
    codes = _codes(x, model["cuts"])
    out = np.full(len(x), model["start"])
    for tree in model["trees"]:
        out = out + _apply(tree, codes, model["depth"])
    return out


# ── candidates and selection ────────────────────────────────────────────────────────────────

def _fit_parts(x: np.ndarray, y: np.ndarray, want: set[str]) -> dict:
    parts = {}
    if want & {"ridge", "blend"}:
        parts["ridge"] = ridge_fit(x, y)
    if "ridge_log" in want:
        parts["ridge_log"] = ridge_fit(x, np.log1p(np.maximum(y, 0.0)))
    if want & {"gbm", "blend"}:
        parts["gbm"] = gbm_fit(x, y)
    if "gbm_log" in want:
        parts["gbm_log"] = gbm_fit(x, np.log1p(np.maximum(y, 0.0)))
    return parts


def _predict_parts(choice: str, parts: dict, mean: float, x: np.ndarray) -> np.ndarray:
    if choice == "naive":
        return np.full(len(x), mean)
    if choice == "ridge":
        return ridge_predict(parts["ridge"], x)
    if choice == "ridge_log":
        return np.expm1(ridge_predict(parts["ridge_log"], x))
    if choice == "gbm":
        return gbm_predict(parts["gbm"], x)
    if choice == "gbm_log":
        return np.expm1(gbm_predict(parts["gbm_log"], x))
    if choice == "blend":
        return (ridge_predict(parts["ridge"], x) + gbm_predict(parts["gbm"], x)) / 2.0
    raise ValueError(choice)


def _combine(weights: dict, parts: dict, mean: float, x: np.ndarray, floor: float | None) -> np.ndarray:
    out = np.zeros(len(x))
    for c, w in weights.items():
        out = out + w * _floor(_predict_parts(c, parts, mean, x), floor)
    return out


def simplex_weights(preds: dict[str, np.ndarray], y: np.ndarray) -> dict[str, float]:
    """Least squares over the simplex (w >= 0, sum 1), exact by subset enumeration."""
    names = list(preds)
    best = None
    for mask in range(1, 2 ** len(names)):
        subset = [c for i, c in enumerate(names) if mask >> i & 1]
        p = np.stack([preds[c] for c in subset], axis=1)
        k = len(subset)
        kkt = np.zeros((k + 1, k + 1))
        kkt[:k, :k], kkt[:k, k], kkt[k, :k] = 2 * p.T @ p, 1.0, 1.0
        rhs = np.concatenate([2 * p.T @ y, [1.0]])
        w = np.linalg.lstsq(kkt, rhs, rcond=None)[0][:k]
        if (w < -1e-10).any():
            continue
        w = np.clip(w, 0.0, None)
        w = w / w.sum()
        sse = float(((y - p @ w) ** 2).sum())
        key = (round(sse, 6), k, [names.index(c) for c in subset])
        if best is None or key < best[0]:
            best = (key, {c: float(v) for c, v in zip(subset, w) if v > 1e-9})
    return best[1]


def _floor(p: np.ndarray, floor: float | None) -> np.ndarray:
    return np.maximum(p, floor) if floor is not None else p


def _metrics(y: np.ndarray, p: np.ndarray) -> dict:
    sst = float(((y - y.mean()) ** 2).sum())
    sse = float(((y - p) ** 2).sum())
    return {"sse": sse, "r2": 1.0 - sse / sst if sst else 0.0, "mae": float(np.abs(y - p).mean())}


def fit_select(rows: list[dict], num: list[str], cat: list[str], floor: float | None = 0.0,
               candidates: list[str] | None = None) -> dict:
    """Pick the candidate by inner CV on `rows`, then refit it on all of `rows`."""
    names = [c for c in CANDIDATES if c in (candidates or CANDIDATES)]
    y = np.array([float(r["y"]) for r in rows])
    inner = {}
    if len(rows) >= MIN_INNER_ROWS and len(names) > 1:
        oof = {c: np.zeros(len(rows)) for c in names}
        for test_idx in folds(len(rows)):
            train_idx = np.setdiff1d(np.arange(len(rows)), test_idx)
            tr = [rows[i] for i in train_idx]
            enc = fit_encoder(tr, num, cat)
            x_tr, x_te = encode(enc, tr), encode(enc, [rows[i] for i in test_idx])
            parts = _fit_parts(x_tr, y[train_idx], set(names))
            mean = float(y[train_idx].mean())
            for c in names:
                oof[c][test_idx] = _floor(_predict_parts(c, parts, mean, x_te), floor)
        inner = {c: _metrics(y, oof[c]) for c in names}
        weights = simplex_weights({c: oof[c] for c in names if c in BASE}, y)
        inner["stack"] = _metrics(y, sum(w * oof[c] for c, w in weights.items()))
    else:
        weights = {"ridge" if "ridge" in names else names[0]: 1.0}
    choice = next(iter(weights)) if len(weights) == 1 else "stack"
    enc = fit_encoder(rows, num, cat)
    x = encode(enc, rows)
    want = {c for c in weights if c != "naive"}
    parts = _fit_parts(x, y, want) if want else {}
    col_means = [float(v) for v in x.mean(axis=0)] if x.shape[1] else []
    return {"recipe": RECIPE, "choice": choice, "weights": weights, "floor": floor,
            "mean": float(y.mean()), "encoder": enc, "parts": parts, "column_means": col_means,
            "inner_cv": {c: {"r2": round(m["r2"], 4), "mae": round(m["mae"], 4)}
                         for c, m in inner.items()},
            "folds": INNER_FOLDS if inner else 0, "rows": len(rows)}


def predict(model: dict, rows: list[dict]) -> np.ndarray:
    x = encode(model["encoder"], rows)
    weights = model.get("weights") or {model["choice"]: 1.0}
    return _floor(_combine(weights, model["parts"], model["mean"], x, model["floor"]), model["floor"])


def explain(model: dict, row: dict, unit: str, top: int = 3) -> list[dict]:
    """Ridge: each source feature's push away from the average training row (in the model's
    scale); trees: the features the trees split on most."""
    choice = model["choice"]
    if choice == "stack":                    # explained through its heaviest component
        choice = max(model["weights"].items(), key=lambda kv: (kv[1], kv[0]))[0]
    enc = model["encoder"]
    if choice in ("ridge", "ridge_log", "blend"):
        part = model["parts"]["ridge" if choice != "ridge_log" else "ridge_log"]
        x = encode(enc, [row])[0]
        pushes: dict[str, float] = {}
        for source, w, v, m in zip(enc["sources"], part["coef"], x, model["column_means"]):
            pushes[source] = pushes.get(source, 0.0) + w * (v - m)
        ordered = sorted(pushes.items(), key=lambda kv: (-abs(kv[1]), kv[0]))[:top]
        scale = "log1p_" + unit if choice == "ridge_log" else unit
        return [{"code": "FEATURE_CONTRIBUTION",
                 "params": {"feature": k, "value": _level(row.get(k)),
                            "contribution": f"{v:.4f}", "unit": scale,
                            "direction": "up" if v > 0 else "down" if v < 0 else "none"}}
                for k, v in ordered]
    if choice in ("gbm", "gbm_log"):
        imp: dict[str, float] = {}
        for source, v in zip(enc["sources"], model["parts"][choice]["importance"]):
            imp[source] = imp.get(source, 0.0) + v
        ordered = sorted(imp.items(), key=lambda kv: (-kv[1], kv[0]))[:top]
        return [{"code": "TREE_MODEL_FEATURE", "params": {"feature": k, "value": _level(row.get(k)),
                                                          "split_share": f"{v:.4f}"}}
                for k, v in ordered]
    return []
