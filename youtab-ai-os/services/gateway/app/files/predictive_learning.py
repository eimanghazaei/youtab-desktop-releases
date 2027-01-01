# Adapted pure R4 numerical/feature module; canonical upload/Brain owns execution and authority.
"""Pure training, validation and calibration built on predictive_regression; no store.

regression.fit does the solving and certifies the coefficients; this module only adds what a
served model needs on top: a time-ordered split, a naive baseline to beat, calibration, a
version tied to the exact training rows, and the per-row explanation.

The split is train 60 % / calibration 20 % / test 20 % in time order. The calibrator and the
F1 threshold are learned on the calibration slice, and every published metric comes from the
test slice, which nothing was fitted on. The served model is the one that was measured.
"""
from __future__ import annotations

import bisect
import hashlib
import heapq
import json
import math

from datetime import date, datetime, timezone
from decimal import ROUND_HALF_UP, Decimal

from typing import Any, Callable

from . import predictive_regression as regression

from .predictive_common import Refusal
from .predictive_common import PredictiveRefusal, dec, prob, quantile

#: Bump when a builder or the training recipe changes; it is part of every version id.
CODE_VERSION = "1"
SPLIT = (0.6, 0.2)
#: regression.py solves dense normal equations in plain Python; past this many rows the fit is
#: done on an every-k-th sample in time order (all positives kept for a classifier). The
#: calibration and test slices are thinned the same systematic way, never by class, so the
#: published metrics stay unbiased. The counts say when this happened.
MAX_FIT_ROWS = 20_000
MAX_SCORE_ROWS = 20_000


# ── split ───────────────────────────────────────────────────────────────────────────────────

def time_split(rows: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """Train, calibration and test slices in time order. Equal timestamps stay together."""
    ordered = sorted(rows, key=lambda row: (row["_t"], str(row["_id"])))
    total = len(ordered)
    train, calib, test = [], [], []
    index = 0
    while index < total:
        stamp = ordered[index]["_t"]
        group = []
        while index < total and ordered[index]["_t"] == stamp:
            group.append(ordered[index])
            index += 1
        if len(train) < SPLIT[0] * total:
            train.extend(group)
        elif len(train) + len(calib) < (SPLIT[0] + SPLIT[1]) * total:
            calib.extend(group)
        else:
            test.extend(group)
    # Purge labels whose outcomes were not known before the next slice starts.
    # The canonical source adapter supplies _label_t in the same time units as _t.
    if calib:
        boundary=calib[0]["_t"]
        train=[r for r in train if r.get("_label_t",r["_t"])<boundary]
    if test:
        boundary=test[0]["_t"]
        calib=[r for r in calib if r.get("_label_t",r["_t"])<boundary]
        if not calib:
            # A long outcome horizon can erase the entire nominal20% window.
            # Reserve the newest mature timestamp groups from the earlier
            # prefix, WITHOUT moving or reading test outcomes/class labels.
            eligible=[r for r in ordered if r["_t"]<boundary and r.get("_label_t",r["_t"])<boundary]
            if eligible:
                desired=max(1,math.ceil(SPLIT[1]*total))
                start=eligible[max(0,len(eligible)-desired)]["_t"]
                calib=[r for r in eligible if r["_t"]>=start]
                train=[r for r in ordered if r["_t"]<start and r.get("_label_t",r["_t"])<start]
    return train, calib, test


def require(counts: dict, minimums: dict) -> None:
    """Refuse with the first count that is below its minimum. Counts travel with it."""
    for key, minimum in minimums.items():
        if counts.get(key, 0) < minimum:
            raise PredictiveRefusal("INSUFFICIENT_DATA", "BELOW_MINIMUM",
                                    params={"field": key, "minimum": str(minimum)},
                                    counts=counts)


def thin(rows: list[dict], cap: int, keep_positive: bool = False) -> list[dict]:
    """Every k-th row (time order kept). With keep_positive (classifiers), the rarer class is
    kept whole while it fits in half the cap and the other class is thinned around it: rare
    events (fraud) keep every example. When even the rarer class is that common, both are
    thinned by the same stride, which keeps the class mix as it is."""
    if len(rows) <= cap:
        return rows
    if keep_positive:
        positives = [row for row in rows if row["y"] >= 0.5]
        negatives = [row for row in rows if row["y"] < 0.5]
        rare, common = sorted((positives, negatives), key=len)
        if len(rare) <= cap // 2:
            step = math.ceil(len(common) / max(cap - len(rare), 1))
            kept = set(id(row) for row in rare) | set(id(row) for row in common[::step])
            return [row for row in rows if id(row) in kept]
    step = math.ceil(len(rows) / cap)
    return rows[::step]


# ── metrics ─────────────────────────────────────────────────────────────────────────────────

def auc(labels: list[float], scores: list[float]) -> float | None:
    """Mann-Whitney AUC with average ranks for ties."""
    pairs = sorted(zip(scores, labels))
    ranks = [0.0] * len(pairs)
    index = 0
    while index < len(pairs):
        end = index
        while end + 1 < len(pairs) and pairs[end + 1][0] == pairs[index][0]:
            end += 1
        for position in range(index, end + 1):
            ranks[position] = (index + end) / 2.0 + 1.0
        index = end + 1
    positives = sum(1 for _, label in pairs if label >= 0.5)
    negatives = len(pairs) - positives
    if positives == 0 or negatives == 0:
        return None
    rank_sum = sum(rank for rank, (_, label) in zip(ranks, pairs) if label >= 0.5)
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def auc_lower(value: float, positives: int, negatives: int) -> float:
    """One-sided 95 % lower bound (Hanley-McNeil standard error)."""
    q1 = value / (2 - value)
    q2 = 2 * value * value / (1 + value)
    variance = (value * (1 - value) + (positives - 1) * (q1 - value * value)
                + (negatives - 1) * (q2 - value * value)) / (positives * negatives)
    return value - 1.6449 * math.sqrt(max(variance, 0.0))


def f1(labels: list[float], predicted: list[int]) -> float:
    tp = sum(1 for y, p in zip(labels, predicted) if p and y >= 0.5)
    fp = sum(1 for y, p in zip(labels, predicted) if p and y < 0.5)
    fn = sum(1 for y, p in zip(labels, predicted) if not p and y >= 0.5)
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def brier(labels: list[float], probabilities: list[float]) -> float:
    return sum((p - y) ** 2 for y, p in zip(labels, probabilities)) / len(labels)


def mae(actual: list[float], predicted: list[float]) -> float:
    return sum(abs(a - p) for a, p in zip(actual, predicted)) / len(actual)


def mape(actual: list[float], predicted: list[float]) -> tuple[float | None, int]:
    """Mean absolute percentage error over non-zero actuals, and how many zeros were left out."""
    kept = [(a, p) for a, p in zip(actual, predicted) if a != 0]
    if not kept:
        return None, len(actual)
    return sum(abs(a - p) / abs(a) for a, p in kept) / len(kept), len(actual) - len(kept)


# ── calibration ─────────────────────────────────────────────────────────────────────────────

def isotonic(scores: list[float], labels: list[float], prior: float,
             weights: list[float] | None = None) -> list[list[float]]:
    """Pool-adjacent-violators on (score, label). Blocks are [min_score, max_score, rate].

    Each block rate is shrunk toward the prior with two pseudo-rows, so a block of three rows
    never publishes a hard 0 or 1. With `weights` (recency), rows count by their weight.
    """
    pairs = sorted(zip(scores, labels, weights or [1.0] * len(scores)))
    blocks: list[list[float]] = []          # [min, max, sum_y, n]
    for score, label, weight in pairs:
        blocks.append([score, score, label * weight, weight])
        while len(blocks) > 1 and blocks[-2][2] / blocks[-2][3] >= blocks[-1][2] / blocks[-1][3]:
            last = blocks.pop()
            blocks[-1][1] = last[1]
            blocks[-1][2] += last[2]
            blocks[-1][3] += last[3]
    if weights is None:
        return [[low, high, (total + 2 * prior) / (count + 2)] for low, high, total, count in blocks]
    # weighted: the two pseudo-rows weigh as two average rows, and a second pool keeps the
    # shrunk map monotone (so the served probability ranks exactly like the raw score)
    pseudo = 2 * sum(weights) / len(weights)
    pooled: list[list[float]] = []          # [min, max, rate, weight]
    for low, high, total, count in blocks:
        pooled.append([low, high, (total + pseudo * prior) / (count + pseudo), count + pseudo])
        while len(pooled) > 1 and pooled[-2][2] >= pooled[-1][2]:
            last = pooled.pop()
            mass = pooled[-1][3] + last[3]
            pooled[-1][2] = (pooled[-1][2] * pooled[-1][3] + last[2] * last[3]) / mass
            pooled[-1][1], pooled[-1][3] = last[1], mass
    return [[low, high, rate] for low, high, rate, _ in pooled]


def calibrate(blocks: list[list[float]], score: float) -> float:
    """Step function over the blocks: the last block that starts at or below the score."""
    starts = [block[0] for block in blocks]
    position = bisect.bisect_right(starts, score) - 1
    return blocks[max(position, 0)][2]


def reliability(labels: list[float], probabilities: list[float], bins: int = 5) -> list[dict]:
    table = []
    for index in range(bins):
        low, high = index / bins, (index + 1) / bins
        members = [(y, p) for y, p in zip(labels, probabilities)
                   if low <= p < high or (index == bins - 1 and p == 1.0)]
        if members:
            table.append({"bin": f"{dec(low, 1)}-{dec(high, 1)}", "n": str(len(members)),
                          "mean_probability": prob(sum(p for _, p in members) / len(members)),
                          "observed_rate": prob(sum(y for y, _ in members) / len(members))})
    return table


# ── online recalibration (shared) ───────────────────────────────────────────────────────────
#
# Regressors (repair 2, M10): adaptive conformal inference as two-sided quantile tracking
# (Angelopoulos, Candes, Tibshirani 2023, the P-control form of Gibbs and Candes' ACI). Each
# side of the 80 % band is a residual quantile that moves by eta * (miss - 0.1) every time an
# outcome is realised; a prediction only ever sees outcomes realised strictly before its own
# time (delivery and payment outcomes are realised `delay` days after the prediction). The step
# size is picked by replaying the tracker over the later half of the calibration slice (started
# from the plain band of its earlier half); the test slice is never looked at. The tracker then
# runs on, in time order, through the test slice (the sequential holdout) and its final state,
# after every realised outcome, is the band that is served. The state lives in the artifact, so
# it is stored per scope and per model_version and restarts on every retrain.
#
# Classifiers: isotonic weighted toward the newest calibration rows (collectability, M9) and a
# label-shift correction of the scoring period's base rate from its UNLABELLED rows (Saerens,
# Latinne, Decaestecker 2002, EM), guarded by a minimum row count, convergence and a cap.

#: Part of the version digest of every model that uses it.
ACI_RECIPE = "aci_quantile_tracking_v1"
CLASSIFIER_RECIPE = "time_local_isotonic_v1+label_shift_em_v1"
#: Step sizes tried (a share of the starting band's width per realised outcome); 0 = static.
ACI_GAMMAS = (0.0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
ACI_SIDE = 0.1                       # miss rate per side of the 80 % band
ACI_MIN_COVER = 0.795                # a step size must cover this on the calibration replay
#: Fewer rows than this in either half of the calibration replay: the step size cannot be chosen
#: honestly (a short replay rewards over-reacting steps), so no tracker, static band.
ACI_MIN_ROWS = 50
#: Candidate half-lives of the isotonic recency weights (share of distinct timestamps).
RECENCY_HALF_LIVES = (None, 0.5, 0.25, 0.1)
#: Fewer rows than this in either half of a calibration replay: no tracker, static band.
BACKTEST_MIN = 10
#: Label shift guards: rows, iterations, tolerance, largest shift in log-odds.
SHIFT_MIN_ROWS = 50
SHIFT_MAX_ITER = 200
SHIFT_TOL = 1e-6
SHIFT_MAX_LOGIT = 2.0


def as_time(value) -> float | None:
    """A sortable day count for a timestamp (date, datetime, ISO text, month index), or None
    when the value is not a time at all (a tabular row without a time column)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        return value.toordinal() + (value.hour * 3600 + value.minute * 60 + value.second) / 86400
    if isinstance(value, date):
        return float(value.toordinal())
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return as_time(datetime.fromisoformat(value))
        except ValueError:
            return None
    return None


def _stamp_ranks(times: list) -> tuple[list[int], int]:
    """Rank of each row's timestamp among the distinct timestamps (0 = oldest)."""
    distinct = sorted(set(times))
    position = {stamp: index for index, stamp in enumerate(distinct)}
    return [position[stamp] for stamp in times], len(distinct)


def recency_weights(times: list, half_life: float | None) -> list[float]:
    """1.0 for the newest timestamp, halving every `half_life` share of the distinct stamps."""
    if half_life is None:
        return [1.0] * len(times)
    ranks, stamps = _stamp_ranks(times)
    span = max(half_life * stamps, 1e-9)
    return [0.5 ** ((stamps - 1 - rank) / span) for rank in ranks]


def _halves(times: list) -> tuple[list[int], list[int]]:
    ranks, stamps = _stamp_ranks(times)
    cut = stamps // 2
    early = [i for i, rank in enumerate(ranks) if rank < cut]
    late = [i for i, rank in enumerate(ranks) if rank >= cut]
    return early, late


def split_band(residuals: list[float]) -> dict:
    """Plain split-conformal q10/q50/q90 with the (n+1) correction."""
    values = sorted(residuals)
    n = len(values)
    return {"q10": values[max(math.floor((n + 1) * 0.1) - 1, 0)], "q50": quantile(values, 0.5),
            "q90": values[min(math.ceil((n + 1) * 0.9) - 1, n - 1)]}


def _aci_pass(events: list[tuple], lo: float, hi: float, eta: float):
    """Replay the tracker. events: (t_predict, t_realised, residual, size). Returns the band
    issued to each event, the final band after every outcome and the number of updates."""
    order = sorted(range(len(events)), key=lambda i: (events[i][0], i))
    issued: list = [None] * len(events)
    pending: list = []
    updates, seq, i = 0, 0, 0

    def update(item):
        nonlocal lo, hi, updates
        _, _, r, low, high = item
        hi += eta * ((1.0 if r > high else 0.0) - ACI_SIDE)
        lo -= eta * ((1.0 if r < low else 0.0) - ACI_SIDE)
        if lo > hi:
            lo = hi = (lo + hi) / 2
        updates += 1

    while i < len(order):
        now = events[order[i]][0]
        while pending and pending[0][0] < now:          # strictly before this prediction
            update(heapq.heappop(pending))
        while i < len(order) and events[order[i]][0] == now:
            k = order[i]
            issued[k] = (lo, hi)
            heapq.heappush(pending, (events[k][1], seq, events[k][2], lo, hi))
            seq += 1
            i += 1
    while pending:
        update(heapq.heappop(pending))
    return issued, lo, hi, updates


def _band_scores(events: list[tuple], bands: list[tuple]) -> dict:
    """Coverage, mean width (target units), Winkler 80 % interval score and the worst rolling
    window coverage (rows in prediction-time order, window = max(50, n/10))."""
    n = len(events)
    order = sorted(range(n), key=lambda i: (events[i][0] if events[i][0] is not None else 0.0, i))
    hits, width, score = [], 0.0, 0.0
    for k in order:
        _, _, r, w = events[k]
        lo, hi = bands[k]
        hit = lo <= r <= hi
        hits.append(1 if hit else 0)
        width += (hi - lo) * w
        score += (hi - lo) * w + (10.0 * (lo - r) * w if r < lo else 0.0) + \
            (10.0 * (r - hi) * w if r > hi else 0.0)
    window = min(max(50, n // 10), n) if n else 0
    worst = 1.0
    if window:
        running = sum(hits[:window])
        worst = running / window
        for j in range(window, n):
            running += hits[j] - hits[j - window]
            worst = min(worst, running / window)
    return {"coverage": sum(hits) / max(n, 1), "mean_width": width / max(n, 1),
            "interval_score": score / max(n, 1), "worst_window_coverage": worst, "window": window}


def aci_band(calib: list[tuple], test: list[tuple]) -> dict:
    """The served 80 % band for one regressor (model or baseline).

    calib/test: (t_predict, t_realised, residual, size) per row, residuals already divided by
    size. Returns q10/q50/q90 to serve (the tracker's final state; static when there is no
    time order or too little calibration), the static band, the chosen step and a test report
    that compares the static band and the tracker on the same test rows (reported only)."""
    # Outcome maturity matters inside calibration replay too, not just between
    # the outer train/calibration/test slices.
    if test and all(e[0] is not None and e[1] is not None for e in calib+test):
        boundary=min(e[0] for e in test)
        calib=[e for e in calib if e[1]<boundary]
    if not calib:raise PredictiveRefusal("INSUFFICIENT_DATA","NO_MATURE_CALIBRATION_OUTCOMES")
    static = split_band([e[2] for e in calib])
    static_test = _band_scores(test, [(static["q10"], static["q90"])] * len(test))
    times = [e[0] for e in calib]
    temporal = all(t is not None for t in times + [e[0] for e in test])
    early, late = _halves(times) if temporal else ([], [])
    if late:
        known_before=min(calib[i][0] for i in late)
        early=[i for i in early if calib[i][1]<known_before]
    out = {"static": {"q10": dec(static["q10"], 4), "q90": dec(static["q90"], 4)}, "q50": static["q50"],
           "recipe": ACI_RECIPE}
    if not temporal or len(early) < ACI_MIN_ROWS or len(late) < ACI_MIN_ROWS:
        out.update(q10=static["q10"], q90=static["q90"], method="split_conformal_residual_quantiles",
                   aci={"status": "not_temporal" if not temporal else "too_few_calibration_rows"},
                   test_report={"static": _rounded(static_test), "aci": None})
        return out
    init = split_band([calib[i][2] for i in early])
    scale = max(init["q90"] - init["q10"], 1e-9)
    replay = [calib[i] for i in late]
    sims = []
    for gamma in ACI_GAMMAS:
        issued, _, _, _ = _aci_pass(replay, init["q10"], init["q90"], gamma * scale)
        sims.append(dict(_band_scores(replay, issued), gamma=gamma))
    eligible = [s for s in sims if s["coverage"] >= ACI_MIN_COVER]
    pick = min(eligible, key=lambda s: (s["interval_score"], s["gamma"])) if eligible \
        else max(sims, key=lambda s: (s["coverage"], -s["gamma"]))
    issued, lo, hi, updates = _aci_pass(replay + list(test), init["q10"], init["q90"],
                                        pick["gamma"] * scale)
    # A finite batch read has no subsequent outcome feedback. Never serve a
    # shrunken adaptive end-state narrower than the original calibration band.
    # The envelope is fixed from calibration, not chosen from held-out coverage.
    raw_aci_test = _band_scores(test, issued[len(replay):])
    enveloped=[(min(a,static["q10"]),max(b,static["q90"])) for a,b in issued[len(replay):]]
    aci_test = _band_scores(test,enveloped)
    out.update(q10=min(lo,static["q10"]), q90=max(hi,static["q90"]), method="aci_with_static_conformal_envelope",
               aci={"status": "on", "gamma": dec(pick["gamma"], 4), "eta": dec(pick["gamma"] * scale, 6),
                    "start": {"q10": dec(init["q10"], 4), "q90": dec(init["q90"], 4)},
                    "state": {"q10": dec(lo, 4), "q90": dec(hi, 4), "updates": str(updates)},
                    "calibration_replay": [{"gamma": dec(s["gamma"], 4), "coverage": dec(s["coverage"], 4),
                                            "interval_score": dec(s["interval_score"], 4)} for s in sims]},
               test_report={"static": _rounded(static_test), "aci": _rounded(aci_test),"raw_aci":_rounded(raw_aci_test)})
    return out


def _rounded(scores: dict) -> dict:
    return {"interval_80_coverage": dec(scores["coverage"], 4), "mean_width": dec(scores["mean_width"], 4),
            "worst_window_coverage": dec(scores["worst_window_coverage"], 4), "window": str(scores["window"])}


def events(row: dict, residual: float, size: float = 1.0,
           delay: Callable[[dict], float] | None = None) -> tuple:
    """(t_predict, t_realised, residual, size) for one row: realised `delay` days after its
    time, or right after it (strictly before any later prediction) without a delay."""
    t = as_time(row.get("_t"))
    if t is None:
        return (None, None, residual, size)
    return (t, t + (max(float(delay(row)), 0.0) if delay else 0.0), residual, size)


def served_coverage(band: dict) -> str:
    """Holdout coverage of the band that is actually served (the tracker when it is on)."""
    report = band["test_report"]
    return (report["aci"] or report["static"])["interval_80_coverage"]


def band_fields(band: dict) -> dict:
    """The calibration-dict fields a served band carries."""
    return {"method": band["method"], "q10": band["q10"], "q50": band["q50"], "q90": band["q90"],
            "recipe": band["recipe"], "static": band["static"], "aci": band["aci"],
            "test_report": band["test_report"]}


# ── M11: the honesty rule for every served interval ─────────────────────────────────────────
#: Every p10/p90 (or lower/upper) band carries the holdout coverage of the model version that
#: serves it, measured at training time on that tenant's own time-ordered test slice and stored
#: in the version artifact. Never a public number, never the nominal level when unmeasured.
COVERAGE_NOMINAL = "0.80"
COVERAGE_SLACK = "0.01"
COVERAGE_SOURCES = ("holdout_static", "holdout_aci", "not_measured")


def _percent(value) -> str:
    return str((Decimal(str(value)) * 100).quantize(Decimal(1), rounding=ROUND_HALF_UP))





def interval_coverage(measured, source: str | None) -> dict:
    """The four coverage fields for one served band. `measured` is the stored holdout coverage
    (a number or Decimal string) or None; `source` is holdout_static or holdout_aci."""
    if measured is None or source not in ("holdout_static", "holdout_aci"):
        return {"coverage_nominal": COVERAGE_NOMINAL, "coverage_measured": None,
                "coverage_source": "not_measured", "band_undercovers": None}
    value = Decimal(str(measured)).quantize(Decimal("0.0001"))
    return {"coverage_nominal": COVERAGE_NOMINAL, "coverage_measured": str(value),
            "coverage_source": source,
            "band_undercovers": value < Decimal(COVERAGE_NOMINAL) - Decimal(COVERAGE_SLACK)}


def stored_coverage(holder: dict | None, metric: str = "interval_80_coverage",
                    calibration: dict | None = None) -> dict:
    """Coverage fields read from a version artifact (or one of its targets): the holdout metric
    stored when that version was trained; the source is the tracker when it was on for the
    served band. No stored metric -> not_measured (never the nominal level)."""
    holder = holder or {}
    value = next((m.get("value") for m in holder.get("metrics") or []
                  if isinstance(m, dict) and m.get("name") == metric), None)
    cal = calibration if calibration is not None else holder.get("calibration") or {}
    on = isinstance(cal, dict) and (cal.get("aci") or {}).get("status") == "on"
    return interval_coverage(value, "holdout_aci" if on else "holdout_static")





def ece(labels: list[float], probabilities: list[float], bins: int = 5) -> float:
    """Expected calibration error over the same equal-width bins as `reliability`."""
    total, gap = len(labels), 0.0
    for index in range(bins):
        low, high = index / bins, (index + 1) / bins
        members = [(y, p) for y, p in zip(labels, probabilities)
                   if low <= p < high or (index == bins - 1 and p == 1.0)]
        if members:
            gap += len(members) / total * abs(sum(p for _, p in members) / len(members)
                                             - sum(y for y, _ in members) / len(members))
    return gap


def _shift(p: float, ratio_1: float, ratio_0: float) -> float:
    a, b = ratio_1 * p, ratio_0 * (1.0 - p)
    return a / (a + b) if a + b > 0 else p


def label_shift(probabilities: list[float], train_rate: float, min_rows: int = SHIFT_MIN_ROWS,
                max_iter: int = SHIFT_MAX_ITER, tol: float = SHIFT_TOL,
                max_logit: float = SHIFT_MAX_LOGIT) -> tuple[list[float], dict]:
    """EM prior adjustment (Saerens et al. 2002) of calibrated probabilities to the base rate of
    the rows being scored, estimated from those rows' probabilities alone (no labels).

    `train_rate` is the base rate the calibrator was fitted to. Guards: at least `min_rows`
    rows, convergence within `max_iter`, and a shift of at most `max_logit` in log-odds. When a
    guard fails the probabilities come back unchanged with the reason; ranking never changes."""
    info = {"method": "label_shift_em", "rows": str(len(probabilities)),
            "calibration_rate": prob(train_rate)}
    n = len(probabilities)
    if n < min_rows:
        return list(probabilities), dict(info, status="skipped", reason_code="SHIFT_TOO_FEW_ROWS",
                                         minimum=str(min_rows))
    if not 0.0 < train_rate < 1.0:
        return list(probabilities), dict(info, status="skipped", reason_code="SHIFT_DEGENERATE_PRIOR")
    rate, converged, iterations = train_rate, False, 0
    for iterations in range(1, max_iter + 1):
        r1, r0 = rate / train_rate, (1.0 - rate) / (1.0 - train_rate)
        new = sum(_shift(p, r1, r0) for p in probabilities) / n
        new = min(max(new, 1e-6), 1.0 - 1e-6)
        if abs(new - rate) < tol:
            rate, converged = new, True
            break
        rate = new
    info.update(iterations=str(iterations), estimated_rate=prob(rate))
    if not converged:
        return list(probabilities), dict(info, status="skipped", reason_code="SHIFT_NOT_CONVERGED")
    move = math.log(rate / (1 - rate)) - math.log(train_rate / (1 - train_rate))
    info["shift_logit"] = dec(move, 4)
    if abs(move) > max_logit:
        return list(probabilities), dict(info, status="skipped", reason_code="SHIFT_ABOVE_CAP",
                                         cap_logit=dec(max_logit, 2))
    r1, r0 = rate / train_rate, (1.0 - rate) / (1.0 - train_rate)
    return [_shift(p, r1, r0) for p in probabilities], dict(info, status="applied")


def time_local_isotonic(scores: list[float], labels: list[float], times: list,
                        prior: float) -> tuple[list[list[float]], dict]:
    """Isotonic calibration weighted toward the newest end of the calibration slice.

    The half-life is picked by Brier on the later half of the calibration slice after fitting
    on its earlier half (ties: plain). Plain is the old fit exactly (shrunk to the train prior);
    a weighted fit shrinks toward the weighted (recent) base rate instead. A monotone map of
    the same score, so AUC does not move.
    """
    def fit(idx, half_life):
        sub_times = [times[i] for i in idx]
        weights = recency_weights(sub_times, half_life)
        sub_labels = [labels[i] for i in idx]
        if half_life is None:
            return isotonic([scores[i] for i in idx], sub_labels, prior)
        rate = sum(w * y for w, y in zip(weights, sub_labels)) / sum(weights)
        return isotonic([scores[i] for i in idx], sub_labels, rate, weights)

    early, late = _halves(times)
    backtest, chosen = [], None
    if (len(early) >= BACKTEST_MIN and len(late) >= BACKTEST_MIN
            and len({labels[i] for i in early}) == 2):
        best = None
        for order, half_life in enumerate(RECENCY_HALF_LIVES):
            blocks = fit(early, half_life)
            score = brier([labels[i] for i in late], [calibrate(blocks, scores[i]) for i in late])
            backtest.append({"half_life": "plain" if half_life is None else dec(half_life, 2),
                             "late_half_brier": dec(score, 4)})
            key = (round(score, 12), order)
            if best is None or key < best:
                best, chosen = key, half_life
    blocks = fit(list(range(len(scores))), chosen)
    return blocks, {"method": "isotonic_pav_shrunk" if chosen is None
                    else "time_local_isotonic_pav_shrunk", "recipe": CLASSIFIER_RECIPE,
                    "half_life": "plain" if chosen is None else dec(chosen, 2),
                    "backtest": backtest}


# ── fitting on top of regression.py ─────────────────────────────────────────────────────────

def _fit(kind: str, rows: list[dict], features: list[str], l2: float) -> tuple[Any, dict]:
    hyper = regression.normalise_hyper({"l2": l2, "test_split": 0, "iterations": 200,
                                        "sample": max(len(rows), 50)})
    try:
        return regression.fit(kind, rows, features, "y", hyper=hyper, total=len(rows))
    except Refusal as refusal:
        raise PredictiveRefusal("MODEL_FIT_REFUSED", "REGRESSION_REFUSED",
                                params={"regression_code": refusal.code.value},
                                counts={"train": len(rows)}) from refusal


def varying(train: list[dict], features: list[str]) -> tuple[list[str], list[dict]]:
    """Drop features that never change in the training slice; they carry no information and
    regression.fit would rightly refuse them. The drop is reported, never silent."""
    kept, dropped = [], []
    for name in features:
        if len({str(row.get(name)) for row in train}) > 1:
            kept.append(name)
        else:
            dropped.append({"feature": name, "reason_code": "CONSTANT_IN_TRAINING"})
    if not kept:
        raise PredictiveRefusal("INSUFFICIENT_DATA", "NO_VARYING_FEATURE",
                                counts={"train": len(train)})
    return kept, dropped


def _inputs(model, row: dict) -> list[Any]:
    return [row[name] for name in model.features]


def _design(model, row: dict) -> list[float] | None:
    try:
        return model.encode(_inputs(model, row))
    except Refusal:
        return None                        # a category the model never saw


def design_means(model, rows: list[dict]) -> list[float]:
    designs = [design for design in (_design(model, row) for row in rows) if design is not None]
    return [sum(column) / len(designs) for column in zip(*designs)]


def explain(model, design: list[float], means: list[float], inputs: dict, unit: str,
            top: int = 3) -> list[dict]:
    """Each feature's push away from the average training row, largest first."""
    sources = [spec.column for spec in model.specs for _ in spec.design]
    pushes: dict[str, float] = {}
    for column, weight, value, mean in zip(sources, model.coefficients, design, means):
        pushes[column] = pushes.get(column, 0.0) + weight * (value - mean)
    ordered = sorted(pushes.items(), key=lambda item: (-abs(item[1]), item[0]))[:top]
    out = []
    for column, push in ordered:
        raw = inputs.get(column)
        out.append({"code": "FEATURE_CONTRIBUTION",
                    "params": {"feature": column,
                               "value": raw if isinstance(raw, str) else dec(raw, 4),
                               "contribution": dec(push, 4), "unit": unit,
                               "direction": "up" if push > 0 else "down" if push < 0 else "none"}})
    return out


def _score(model, row: dict) -> float | None:
    """The linear predictor through regression.apply_model, which re-derives it in Decimal."""
    try:
        payload, _verification = regression.apply_model(model, _inputs(model, row))
    except Refusal:
        return None
    return float(payload["score"])


def train_classifier(rows: list[dict], features: list[str], minimums: dict,
                     counts: dict, time_local: bool = False) -> dict:
    """Logistic model + isotonic calibration, judged against the prior-rate baseline.

    With `time_local`, the isotonic map is fitted weighted toward the newest end of the
    calibration slice (`time_local_isotonic`), for targets whose base rate drifts by month."""
    train, calib, test = time_split(rows)
    counts = dict(counts, train=len(train), calibration=len(calib), test=len(test))
    for name, part in (("train", train), ("calibration", calib), ("test", test)):
        counts[f"{name}_positive"] = sum(1 for row in part if row["y"] >= 0.5)
        counts[f"{name}_negative"] = len(part) - counts[f"{name}_positive"]
    require(counts, minimums)
    prior = counts["train_positive"] / len(train)
    train, calib, test = (thin(train, MAX_FIT_ROWS, keep_positive=True),
                          thin(calib, MAX_SCORE_ROWS), thin(test, MAX_SCORE_ROWS))
    if len(train) < counts["train"] or len(test) < counts["test"]:
        counts.update(train_fitted=len(train), calibration_sampled=len(calib),
                      test_sampled=len(test))

    features, constant = varying(train, features)
    model, verification = _fit("logistic", train, features, l2=1.0)

    def scored(part):
        kept = [(row, _score(model, row)) for row in part]
        return [(row, value) for row, value in kept if value is not None], \
            sum(1 for _, value in kept if value is None)

    calib_scored, calib_unseen = scored(calib)
    test_scored, test_unseen = scored(test)
    counts.update(calibration_unseen_category=calib_unseen, test_unseen_category=test_unseen)
    labels_c = [row["y"] for row, _ in calib_scored]
    labels_t = [row["y"] for row, _ in test_scored]
    if len(set(labels_c)) < 2 or len(set(labels_t)) < 2:
        raise PredictiveRefusal("INSUFFICIENT_DATA", "ONE_CLASS_IN_SLICE", counts=counts)

    if time_local:
        blocks, recal = time_local_isotonic([value for _, value in calib_scored], labels_c,
                                            [row["_t"] for row, _ in calib_scored], prior)
    else:
        blocks = isotonic([value for _, value in calib_scored], labels_c, prior)
        recal = {"method": "isotonic_pav_shrunk"}
    calib_prob = [calibrate(blocks, value) for _, value in calib_scored]
    candidates = sorted(set(calib_prob), reverse=True)
    threshold = max(candidates, key=lambda cut: (f1(labels_c, [p >= cut for p in calib_prob]), cut))

    test_raw = [value for _, value in test_scored]
    test_prob = [calibrate(blocks, value) for value in test_raw]
    test_auc = auc(labels_t, test_raw)
    positives = sum(1 for y in labels_t if y >= 0.5)
    negatives = len(labels_t) - positives
    lower = auc_lower(test_auc, positives, negatives)
    model_brier = brier(labels_t, test_prob)
    base_brier = brier(labels_t, [prior] * len(labels_t))
    model_f1 = f1(labels_t, [p >= threshold for p in test_prob])
    rate = positives / len(labels_t)
    base_f1 = 2 * rate / (1 + rate)                 # the constant "always positive" scorer
    beats = lower > 0.5 and model_brier < base_brier
    metrics = [
        {"name": "auc", "value": dec(test_auc, 4), "baseline": "0.5000",
         "lower_95": dec(lower, 4)},
        {"name": "f1", "value": dec(model_f1, 4), "baseline": dec(base_f1, 4),
         "threshold": prob(threshold)},
        {"name": "brier", "value": dec(model_brier, 4), "baseline": dec(base_brier, 4)},
    ]
    return {"task": "classification", "fitted": model.to_payload(), "verification": verification,
            "calibration": dict(recal, blocks=blocks, threshold=threshold,
                                reliability_test=reliability(labels_t, test_prob),
                                **({"ece_test": dec(ece(labels_t, test_prob), 4),
                                    "shift_prior": sum(calib_prob) / len(calib_prob),
                                    "test_report": _isotonic_report(
                                        blocks, [value for _, value in calib_scored], labels_c,
                                        prior, labels_t, test_raw,
                                        sum(calib_prob) / len(calib_prob))} if time_local else {})),
            "baseline": {"kind": "prior_rate", "value": prior},
            "design_means": design_means(model, train), "metrics": metrics,
            "beats_baseline": beats, "counts": counts, "constant_features": constant,
            "model_admission":{"accepted":beats,"auc_lower_95":dec(lower,6),"required_auc_lower_gt":"0.5",
                "brier_improvement":model_brier<base_brier,"test_positive":positives,"test_negative":negatives,
                "reason":"evidence_supports_model" if beats else "insufficient_evidence_of_rank_and_probability_improvement"}}


def _isotonic_report(blocks, calib_scores, labels_c, prior, labels_t, test_raw,
                     shift_prior) -> dict:
    """Isotonic as fitted, plain isotonic, and the label-shift correction estimated from the
    test rows' scores alone (the test slice stands in for the scoring period; its labels are
    used only to report). AUC is on the raw score, so no map here can move it."""
    out = {}
    served = [calibrate(blocks, value) for value in test_raw]
    shifted, info = label_shift(served, shift_prior)
    plain = [calibrate(isotonic(calib_scores, labels_c, prior), value) for value in test_raw]
    for name, probs in (("served", served), ("plain_isotonic", plain), ("label_shifted", shifted)):
        out[name] = {"brier": dec(brier(labels_t, probs), 4), "ece": dec(ece(labels_t, probs), 4),
                     "auc": dec(auc(labels_t, test_raw), 4), "auc_on_probability": dec(auc(labels_t, probs), 4),
                     "reliability_test": reliability(labels_t, probs)}
    out["label_shift"] = dict(info, true_rate_report_only=prob(sum(labels_t) / len(labels_t)))
    return out


def train_regressor(rows: list[dict], features: list[str], minimums: dict, counts: dict,
                    baseline: Callable[[dict, list[dict]], float], baseline_kind: str,
                    floor: float | None = None, scale: str | None = None,
                    ceiling: float | None = None, baseline_band: bool = False,
                    delay: Callable[[dict], float] | None = None) -> dict:
    """Least-squares model with an adaptive conformal 80 % band (`aci_band`, shared by every
    regressor), judged against a naive baseline. `delay` is how many days after its own time a
    row's outcome is realised (delivery, payment); by default right after that time.

    With `scale`, residuals are taken relative to that feature (e.g. a product's recent
    level), so one product's big numbers do not set every other product's interval width.
    With `ceiling`, predictions are clipped to it (a capped target). With `baseline_band`, the
    baseline gets its own split-conformal band on the same calibration slice (and its test
    coverage), so a fallback to a per-row baseline is served with an honest interval too.
    """
    def size(row):
        return max(float(row[scale]), 1.0) if scale else 1.0

    train, calib, test = time_split(rows)
    counts = dict(counts, train=len(train), calibration=len(calib), test=len(test))
    require(counts, minimums)
    full_train = train
    train, calib, test = (thin(train, MAX_FIT_ROWS), thin(calib, MAX_SCORE_ROWS),
                          thin(test, MAX_SCORE_ROWS))
    if len(train) < counts["train"] or len(test) < counts["test"]:
        counts.update(train_fitted=len(train), calibration_sampled=len(calib),
                      test_sampled=len(test))
    features, constant = varying(train, features)
    model, verification = _fit("linear", train, features, l2=0.0)

    def predicted(row):
        value = _score(model, row)
        if value is not None and floor is not None:
            value = max(value, floor)
        if value is not None and ceiling is not None:
            value = min(value, ceiling)
        return value

    calib_pairs = [(row["y"], predicted(row), size(row), row) for row in calib]
    calib_pairs = [(y, p, w, r) for y, p, w, r in calib_pairs if p is not None]
    test_pairs = [(row, predicted(row)) for row in test]
    test_pairs = [(row, p) for row, p in test_pairs if p is not None]
    counts.update(calibration_scored=len(calib_pairs), test_scored=len(test_pairs))
    require(counts, {"calibration_scored": minimums.get("calibration", 1),
                     "test_scored": minimums.get("test", 1)})

    residuals = sorted((y - p) / w for y, p, w, _ in calib_pairs)
    actual = [row["y"] for row, _ in test_pairs]
    guesses = [p for _, p in test_pairs]
    naive = [baseline(row, full_train) for row, _ in test_pairs]
    model_mae, base_mae = mae(actual, guesses), mae(actual, naive)
    model_mape, zeros = mape(actual, guesses)
    base_mape, _ = mape(actual, naive)
    sizes = [size(row) for row, _ in test_pairs]
    band = aci_band([events(r, (y - p) / w, w, delay) for y, p, w, r in calib_pairs],
                    [events(row, (y - p) / w, w, delay)
                     for (row, p), y, w in zip(test_pairs, actual, sizes)])
    metrics = [
        {"name": "mae", "value": dec(model_mae, 4), "baseline": dec(base_mae, 4)},
        {"name": "mape", "value": dec(model_mape, 4), "baseline": dec(base_mape, 4),
         "excluded_zero_actuals": str(zeros)},
        {"name": "interval_80_coverage", "value": served_coverage(band),
         "baseline": "0.8000"},
    ]
    calibration = dict(band_fields(band), residuals=residuals, scale=scale)
    if baseline_band:
        base_band = aci_band([events(row, (row["y"] - baseline(row, full_train)) / size(row),
                                     size(row), delay) for row in calib],
                             [events(row, (y - b) / w, w, delay)
                              for (row, _), y, b, w in zip(test_pairs, actual, naive, sizes)])
        calibration["baseline"] = {"q10": base_band["q10"], "q50": base_band["q50"],
                                   "q90": base_band["q90"], "aci": base_band["aci"],
                                   "test_report": base_band["test_report"]}
        metrics.append({"name": "baseline_interval_80_coverage", "value": served_coverage(base_band),
                        "baseline": "0.8000"})
    return {"task": "regression", "fitted": model.to_payload(), "verification": verification,
            "calibration": calibration,
            "baseline": {"kind": baseline_kind,
                         "train_mean": sum(row["y"] for row in full_train) / len(full_train)},
            "design_means": design_means(model, train), "metrics": metrics,
            "beats_baseline": model_mae < base_mae, "counts": counts,
            "constant_features": constant}


def fitted(artifact: dict):
    return regression.Fitted.from_payload(artifact["fitted"])


def score_row(model, row: dict) -> tuple[float, list[float]] | None:
    design = _design(model, row)
    if design is None:
        return None
    value = _score(model, row)
    return None if value is None else (value, design)


# ── version and store ───────────────────────────────────────────────────────────────────────

def data_hash(name: str, features: list[str], rows: list[dict], extra: dict | None = None) -> str:
    """sha256 over the exact training rows, the features, the recipe and the code version."""
    body = json.dumps({"model": name, "code": CODE_VERSION, "features": features,
                       "extra": extra or {},
                       "rows": sorted((json.dumps(row, sort_keys=True, default=str)
                                       for row in rows))},
                      sort_keys=True, default=str)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()





















