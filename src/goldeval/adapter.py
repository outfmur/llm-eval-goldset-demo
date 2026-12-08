"""Normalize an external score export into the prediction JSONL schema.

A private matcher does not need this repository's features. It writes a CSV
or JSONL with the columns below and this module checks the shape.

Required columns: pair_id, score, scorer, model_version, prompt_version,
resume_version. `grade` may be blank. Any other numeric column is kept under
`scores` next to `score`.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from goldeval.errors import GoldsetError
from goldeval.rubric import GRADES

RUN_FIELDS = ("scorer", "model_version", "prompt_version", "resume_version")
RESERVED = {"pair_id", "score", "grade", *RUN_FIELDS}


def _score(value: object) -> int:
    if isinstance(value, bool) or value is None or value == "":
        raise GoldsetError("score is required")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise GoldsetError(f"score is not a number: {value!r}") from exc
    if not number.is_integer():
        raise GoldsetError(f"score must be an integer 0-100, got {value!r}")
    score = int(number)
    if score < 0 or score > 100:
        raise GoldsetError(f"score {score} is outside 0-100")
    return score


def _grade(value: object) -> str | None:
    if value is None or value == "":
        return None
    grade = str(value).strip().upper()
    if grade in {"", "NULL", "NONE"}:
        return None
    if grade not in GRADES:
        raise GoldsetError(f"grade {value!r} is not H, M, L, N, or blank")
    return grade


def _extra(value: str) -> float:
    try:
        return float(value)
    except ValueError as exc:
        raise GoldsetError(f"extra score column is not numeric: {value!r}") from exc


def normalize_record(row: dict, *, where: str) -> dict:
    if "run" in row and "scores" in row and "pair_id" in row:
        return _normalize_nested(row, where=where)
    missing = [key for key in ("pair_id", "score", *RUN_FIELDS) if row.get(key) in (None, "")]
    if missing:
        raise GoldsetError(f"{where} missing {', '.join(missing)}")
    scores: dict[str, float | int] = {"score": _score(row["score"])}
    for key, value in row.items():
        if key in RESERVED or value in (None, ""):
            continue
        scores[str(key)] = _extra(str(value))
    return {
        "pair_id": str(row["pair_id"]),
        "run": {key: str(row[key]) for key in RUN_FIELDS},
        "scores": scores,
        "predicted_grade": _grade(row.get("grade")),
    }


def _normalize_nested(row: dict, *, where: str) -> dict:
    run = row.get("run")
    scores = row.get("scores")
    if not isinstance(run, dict) or not isinstance(scores, dict):
        raise GoldsetError(f"{where}: run and scores must be objects")
    missing = [key for key in RUN_FIELDS if not run.get(key)]
    if missing:
        raise GoldsetError(f"{where} run missing {', '.join(missing)}")
    if "score" not in scores:
        raise GoldsetError(f"{where}: scores.score is required")
    cleaned = {"score": _score(scores["score"])}
    for key, value in scores.items():
        if key == "score" or value in (None, ""):
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise GoldsetError(f"{where}: scores.{key} must be numeric")
        cleaned[str(key)] = value
    return {
        "pair_id": str(row["pair_id"]),
        "run": {key: str(run[key]) for key in RUN_FIELDS},
        "scores": cleaned,
        "predicted_grade": _grade(row.get("predicted_grade", row.get("grade"))),
    }


def load_external(path: Path) -> list[dict]:
    if not path.is_file():
        raise GoldsetError(f"file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows = []
        for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not raw.strip():
                continue
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise GoldsetError(f"{path}:{line_no}: {exc}") from exc
            rows.append(normalize_record(payload, where=f"{path}:{line_no}"))
        return rows
    if suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise GoldsetError(f"{path} has no header")
            return [
                normalize_record(row, where=f"{path}:{index}")
                for index, row in enumerate(reader, start=2)
            ]
    raise GoldsetError(f"{path} must be .csv or .jsonl")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row, ensure_ascii=False, sort_keys=False) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
