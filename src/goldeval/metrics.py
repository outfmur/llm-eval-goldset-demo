"""Metrics for an ordinal interview grade plus a higher-is-better score.

Grade metrics use the model's grade when it emitted one. Otherwise the score
is cut into H/M/L/N with thresholds fit on the dev split only.

Ordering metrics (concordance, Spearman, top-K) always use the score.
They do not use the fitted grade.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from goldeval.rubric import GOOD_GRADES, GRADES, ORDINAL

TOP_KS = (5, 10, 20)


@dataclass
class ClassScore:
    label: str
    precision: float | None
    recall: float | None
    f1: float | None
    support: int


@dataclass
class ListAtK:
    k: int
    good_share: float | None
    good_capture: float | None
    n_count: int


@dataclass
class SliceMetrics:
    n: int
    accuracy: float | None
    macro_f1: float | None
    kappa_quadratic: float | None
    concordance: float | None
    spearman: float | None
    per_class: list[ClassScore]
    confusion: list[list[int]]
    at_k: list[ListAtK]
    n_good: int
    n_grade_n: int
    calibration_mae: float | None


@dataclass
class CandidateMetrics:
    candidate_id: str
    overall: SliceMetrics
    dev: SliceMetrics
    holdout: SliceMetrics
    grader_kappa: float | None


@dataclass
class MetricReport:
    grade_source: str
    pooled: SliceMetrics
    per_candidate: list[CandidateMetrics]
    dev: SliceMetrics
    holdout: SliceMetrics
    grader_kappa: float | None
    disagreements: list[dict] = field(default_factory=list)


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(values):
        end = cursor
        while end + 1 < len(values) and values[order[end + 1]] == values[order[cursor]]:
            end += 1
        average = (cursor + 1 + end + 1) / 2
        for pos in range(cursor, end + 1):
            ranks[order[pos]] = average
        cursor = end + 1
    return ranks


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 2:
        return None
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    den_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    if den_x == 0 or den_y == 0:
        return None
    return num / (den_x * den_y)


def spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    return _pearson(_ranks(xs), _ranks(ys))


def quadratic_kappa(
    gold: list[str], pred: list[str], labels: tuple[str, ...] = GRADES
) -> float | None:
    """Cohen's kappa with quadratic weights on a fixed ordinal label order."""

    n = len(gold)
    if n == 0 or len(pred) != n:
        return None
    index = {label: i for i, label in enumerate(labels)}
    k = len(labels)
    observed = [[0.0] * k for _ in range(k)]
    for truth, guess in zip(gold, pred, strict=True):
        observed[index[truth]][index[guess]] += 1.0
    row = [sum(observed[i]) for i in range(k)]
    col = [sum(observed[i][j] for i in range(k)) for j in range(k)]
    denom_w = float((k - 1) ** 2)
    num = 0.0
    den = 0.0
    for i in range(k):
        for j in range(k):
            weight = (i - j) ** 2 / denom_w
            expected = row[i] * col[j] / n
            num += weight * observed[i][j]
            den += weight * expected
    if den == 0:
        return 1.0 if num == 0 else None
    return 1.0 - num / den


def concordance(rows: list[dict], *, by: str | None = "candidate_id") -> float | None:
    """Share of gold-differing pairs ordered correctly by score.

    Pairs are compared only inside one candidate. A recruiter ranks one
    person's jobs, not two people's jobs against each other. A tied score
    counts as 0.5, which is also the result of tying every pair.
    """

    credit = 0.0
    count = 0
    for i, left in enumerate(rows):
        for right in rows[i + 1 :]:
            if by is not None and left.get(by) != right.get(by):
                continue
            gold_gap = ORDINAL[left["gold_grade"]] - ORDINAL[right["gold_grade"]]
            if gold_gap == 0:
                continue
            count += 1
            score_gap = left["score"] - right["score"]
            if score_gap == 0:
                credit += 0.5
            elif score_gap * gold_gap > 0:
                credit += 1.0
    if count == 0:
        return None
    return credit / count


def _class_scores(
    gold: list[str], pred: list[str]
) -> tuple[list[ClassScore], list[list[int]], float | None]:
    labels = list(GRADES)
    index = {label: i for i, label in enumerate(labels)}
    matrix = [[0 for _ in labels] for _ in labels]
    for truth, guess in zip(gold, pred, strict=True):
        matrix[index[truth]][index[guess]] += 1
    scores: list[ClassScore] = []
    f1s: list[float] = []
    for label in labels:
        i = index[label]
        support = sum(matrix[i])
        predicted = sum(matrix[r][i] for r in range(len(labels)))
        tp = matrix[i][i]
        if support == 0:
            precision = None if predicted == 0 else tp / predicted
            recall = None
            f1 = None
        elif predicted == 0:
            precision = 0.0
            recall = 0.0
            f1 = 0.0
            f1s.append(f1)
        else:
            precision = tp / predicted
            recall = tp / support
            f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
            f1s.append(f1)
        scores.append(ClassScore(label, precision, recall, f1, support))
    macro = sum(f1s) / len(f1s) if f1s else None
    return scores, matrix, macro


def _at_k(rows: list[dict], k: int) -> ListAtK:
    ordered = sorted(rows, key=lambda row: (-row["score"], row["pair_id"]))
    window = ordered[: min(k, len(ordered))]
    if not window:
        return ListAtK(k, None, None, 0)
    good_in = sum(1 for row in window if row["gold_grade"] in GOOD_GRADES)
    good_all = sum(1 for row in rows if row["gold_grade"] in GOOD_GRADES)
    n_count = sum(1 for row in window if row["gold_grade"] == "N")
    capture = None if good_all == 0 else good_in / good_all
    return ListAtK(k, good_in / len(window), capture, n_count)


def _calibration(rows: list[dict]) -> float | None:
    scored = [row for row in rows if row.get("gold_score") is not None]
    if not scored:
        return None
    return sum(abs(row["score"] - row["gold_score"]) for row in scored) / len(scored)


def slice_metrics(rows: list[dict]) -> SliceMetrics:
    if not rows:
        empty_classes, matrix, _macro = _class_scores([], [])
        return SliceMetrics(
            n=0,
            accuracy=None,
            macro_f1=None,
            kappa_quadratic=None,
            concordance=None,
            spearman=None,
            per_class=empty_classes,
            confusion=matrix,
            at_k=[_at_k([], k) for k in TOP_KS],
            n_good=0,
            n_grade_n=0,
            calibration_mae=None,
        )
    gold = [row["gold_grade"] for row in rows]
    pred = [row["evaluated_grade"] for row in rows]
    correct = sum(1 for truth, guess in zip(gold, pred, strict=True) if truth == guess)
    classes, matrix, macro = _class_scores(gold, pred)
    return SliceMetrics(
        n=len(rows),
        accuracy=correct / len(rows),
        macro_f1=macro,
        kappa_quadratic=quadratic_kappa(gold, pred),
        concordance=concordance(rows),
        spearman=spearman(
            [float(row["score"]) for row in rows],
            [float(ORDINAL[row["gold_grade"]]) for row in rows],
        ),
        per_class=classes,
        confusion=matrix,
        at_k=[_at_k(rows, k) for k in TOP_KS],
        n_good=sum(1 for grade in gold if grade in GOOD_GRADES),
        n_grade_n=sum(1 for grade in gold if grade == "N"),
        calibration_mae=_calibration(rows),
    )


def apply_thresholds(score: float, c_l: int, c_m: int, c_h: int) -> str:
    if score >= c_h:
        return "H"
    if score >= c_m:
        return "M"
    if score >= c_l:
        return "L"
    return "N"


def fit_thresholds(rows: list[dict]) -> dict | None:
    """Pick score cutpoints by quadratic kappa on dev rows only.

    The grid is every 5 points, with ``c_L <= c_M <= c_H``. Ties break toward
    higher dev accuracy, then toward lower cutpoints, so the result is stable.
    """

    dev = [row for row in rows if row["split"] == "dev"]
    if not dev:
        return None
    best: tuple[tuple[float, float, int, int, int], dict] | None = None
    for c_l in range(0, 101, 5):
        for c_m in range(c_l, 101, 5):
            for c_h in range(c_m, 101, 5):
                guessed = [apply_thresholds(row["score"], c_l, c_m, c_h) for row in dev]
                gold = [row["gold_grade"] for row in dev]
                kappa = quadratic_kappa(gold, guessed)
                if kappa is None:
                    continue
                accuracy = sum(
                    1 for truth, guess in zip(gold, guessed, strict=True) if truth == guess
                )
                accuracy /= len(dev)
                key = (round(kappa, 6), round(accuracy, 6), -c_h, -c_m, -c_l)
                if best is None or key > best[0]:
                    best = (
                        key,
                        {
                            "fit_split": "dev",
                            "grid_step": 5,
                            "cL": c_l,
                            "cM": c_m,
                            "cH": c_h,
                            "dev_kappa": kappa,
                            "dev_accuracy": accuracy,
                        },
                    )
    return None if best is None else best[1]


def assign_evaluated_grades(rows: list[dict]) -> dict:
    """Fill ``evaluated_grade`` without looking at holdout labels for the fit."""

    if rows and all(row.get("predicted_grade") in GRADES for row in rows):
        for row in rows:
            row["evaluated_grade"] = row["predicted_grade"]
        return {"source": "model", "thresholds": None}
    thresholds = fit_thresholds(rows)
    if thresholds is None:
        raise ValueError("cannot map scores to grades without a dev split")
    for row in rows:
        predicted = row.get("predicted_grade")
        if predicted in GRADES:
            row["evaluated_grade"] = predicted
        else:
            row["evaluated_grade"] = apply_thresholds(
                row["score"], thresholds["cL"], thresholds["cM"], thresholds["cH"]
            )
    return {"source": "dev_thresholds", "thresholds": thresholds}


def noise_floor(first: list[dict], second: list[dict]) -> dict:
    """Agreement between two passes over the same cases."""

    by_id = {row["pair_id"]: row for row in second}
    if len(by_id) != len(second) or len(first) != len(second):
        raise ValueError("noise-floor passes do not cover the same pairs")
    score_abs = []
    grade_hits = []
    score_hits = 0
    for row in first:
        other = by_id[row["pair_id"]]
        score_abs.append(abs(row["score"] - other["score"]))
        if row["score"] == other["score"]:
            score_hits += 1
        left, right = row.get("predicted_grade"), other.get("predicted_grade")
        if left is not None or right is not None:
            grade_hits.append(left == right)
    return {
        "n": len(first),
        "score_mae": sum(score_abs) / len(score_abs),
        "score_exact_agreement": score_hits / len(first),
        "grade_agreement": (sum(grade_hits) / len(grade_hits)) if grade_hits else None,
    }


def _grader_kappa(rows: list[dict]) -> float | None:
    if not rows or any("grader_a" not in row or "grader_b" not in row for row in rows):
        return None
    return quadratic_kappa(
        [row["grader_a"] for row in rows],
        [row["grader_b"] for row in rows],
    )


def _disagreements(rows: list[dict], limit: int = 8) -> list[dict]:
    misses = [row for row in rows if row["evaluated_grade"] != row["gold_grade"]]

    def severity(row: dict) -> tuple[int, float]:
        distance = abs(ORDINAL[row["gold_grade"]] - ORDINAL[row["evaluated_grade"]])
        return (distance, abs(float(row["score"]) - 50))

    misses.sort(key=severity, reverse=True)
    listed = []
    for row in misses[:limit]:
        listed.append(
            {
                "pair_id": row["pair_id"],
                "candidate_id": row["candidate_id"],
                "job_id": row["job_id"],
                "job_title": row.get("job_title"),
                "candidate_name": row.get("candidate_name"),
                "gold_grade": row["gold_grade"],
                "evaluated_grade": row["evaluated_grade"],
                "score": row["score"],
                "reason": row.get("reason"),
            }
        )
    return listed


def slice_to_dict(metrics: SliceMetrics) -> dict:
    return {
        "n": metrics.n,
        "n_good": metrics.n_good,
        "n_grade_n": metrics.n_grade_n,
        "accuracy": metrics.accuracy,
        "macro_f1": metrics.macro_f1,
        "kappa_quadratic": metrics.kappa_quadratic,
        "concordance": metrics.concordance,
        "spearman": metrics.spearman,
        "calibration_mae": metrics.calibration_mae,
        "per_class": [
            {
                "label": row.label,
                "precision": row.precision,
                "recall": row.recall,
                "f1": row.f1,
                "support": row.support,
            }
            for row in metrics.per_class
        ],
        "confusion": {"labels": list(GRADES), "matrix": metrics.confusion},
        "at_k": [
            {
                "k": row.k,
                "good_share": row.good_share,
                "good_capture": row.good_capture,
                "n_count": row.n_count,
            }
            for row in metrics.at_k
        ],
    }


def report_to_dict(report: MetricReport) -> dict:
    return {
        "grade_source": report.grade_source,
        "pooled": slice_to_dict(report.pooled),
        "dev": slice_to_dict(report.dev),
        "holdout": slice_to_dict(report.holdout),
        "grader_kappa_quadratic": report.grader_kappa,
        "per_candidate": [
            {
                "candidate_id": row.candidate_id,
                "grader_kappa_quadratic": row.grader_kappa,
                "overall": slice_to_dict(row.overall),
                "dev": slice_to_dict(row.dev),
                "holdout": slice_to_dict(row.holdout),
            }
            for row in report.per_candidate
        ],
        "disagreements": report.disagreements,
    }


def evaluate(rows: list[dict], *, grade_source: str) -> MetricReport:
    pooled = slice_metrics(rows)
    dev = slice_metrics([row for row in rows if row["split"] == "dev"])
    holdout = slice_metrics([row for row in rows if row["split"] == "holdout"])
    per_candidate: list[CandidateMetrics] = []
    candidate_ids = sorted({row["candidate_id"] for row in rows})
    for candidate_id in candidate_ids:
        group = [row for row in rows if row["candidate_id"] == candidate_id]
        per_candidate.append(
            CandidateMetrics(
                candidate_id=candidate_id,
                overall=slice_metrics(group),
                dev=slice_metrics([row for row in group if row["split"] == "dev"]),
                holdout=slice_metrics([row for row in group if row["split"] == "holdout"]),
                grader_kappa=_grader_kappa(group),
            )
        )
    return MetricReport(
        grade_source=grade_source,
        pooled=pooled,
        per_candidate=per_candidate,
        dev=dev,
        holdout=holdout,
        grader_kappa=_grader_kappa(rows),
        disagreements=_disagreements(rows),
    )
