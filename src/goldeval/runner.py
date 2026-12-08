"""Score a gold file, or join an external prediction file to it.

Scorers see the posting and the profile. They do not see the gold grade.
The noise floor is a second pass over the same cases.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from goldeval import __version__
from goldeval.adapter import load_external, write_jsonl
from goldeval.errors import GoldsetError, ScorerError
from goldeval.goldset import load_jobs, load_pairs, load_profiles, verify_sources
from goldeval.heuristic import HeuristicScorer, policy_from_prompt
from goldeval.llm import ChatCompletionsScorer, config_from_env
from goldeval.metrics import assign_evaluated_grades, evaluate, noise_floor, report_to_dict

SCHEMA_VERSION = 1


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _grader_grades(pair: dict) -> tuple[str, str]:
    labels = sorted(pair["adjudication"]["labels"], key=lambda row: row["grader"])
    return labels[0]["grade"], labels[1]["grade"]


def _cases(pairs: list[dict], candidates: dict[str, dict], jobs: dict[str, dict]) -> list[dict]:
    cases = []
    for pair in pairs:
        cases.append(
            {
                "pair_id": pair["pair_id"],
                "candidate": candidates[pair["candidate_id"]],
                "job": jobs[pair["job_id"]],
            }
        )
    return cases


def _scorer(name: str, prompt: str):
    if name == "heuristic":
        return HeuristicScorer(policy_from_prompt(prompt))
    if name == "openai":
        base, key, model = config_from_env()
        return ChatCompletionsScorer(base_url=base, api_key=key, model=model)
    raise GoldsetError(f"unknown scorer {name!r}")


def execute(
    *,
    gold_path: Path,
    candidate_path: Path,
    job_path: Path,
    prompt_path: Path,
    scorer_name: str,
) -> dict:
    pairs = load_pairs(gold_path)
    candidates = load_profiles(candidate_path)
    jobs = load_jobs(job_path)
    verify_sources(pairs, candidates, jobs)
    prompt = prompt_path.read_text(encoding="utf-8")
    scorer = _scorer(scorer_name, prompt)
    cases = _cases(pairs, candidates, jobs)
    first = [_score_one(scorer, case, prompt) for case in cases]
    second = [_score_one(scorer, case, prompt) for case in cases]
    prompt_version = prompt_path.stem
    records = []
    for pair, scored in zip(pairs, first, strict=True):
        profile = candidates[pair["candidate_id"]]
        job = jobs[pair["job_id"]]
        grader_a, grader_b = _grader_grades(pair)
        resume_version = str(profile.get("resume_version") or "unversioned")
        prediction = {
            "pair_id": pair["pair_id"],
            "run": {
                "scorer": scorer.name,
                "model_version": scored["model_version"],
                "prompt_version": prompt_version,
                "resume_version": resume_version,
            },
            "scores": {"score": scored["score"], **scored["extras"]},
            "predicted_grade": scored["predicted_grade"],
        }
        records.append(
            {
                "pair_id": pair["pair_id"],
                "candidate_id": pair["candidate_id"],
                "candidate_name": profile.get("name"),
                "job_id": pair["job_id"],
                "job_title": job.get("title"),
                "split": pair["label_meta"]["split"],
                "employer_id": pair["label_meta"]["employer_id"],
                "gold_grade": pair["gold"]["grade"],
                "gold_score": pair["gold"].get("score"),
                "reason": pair["gold"]["reason"],
                "grader_a": grader_a,
                "grader_b": grader_b,
                "score": scored["score"],
                "predicted_grade": scored["predicted_grade"],
                "prediction": prediction,
            }
        )
    grade_info = assign_evaluated_grades(records)
    metric_rows = [
        {
            "pair_id": row["pair_id"],
            "candidate_id": row["candidate_id"],
            "job_id": row["job_id"],
            "split": row["split"],
            "gold_grade": row["gold_grade"],
            "gold_score": row["gold_score"],
            "evaluated_grade": row["evaluated_grade"],
            "score": row["score"],
            "reason": row["reason"],
            "job_title": row["job_title"],
            "candidate_name": row["candidate_name"],
            "grader_a": row["grader_a"],
            "grader_b": row["grader_b"],
        }
        for row in records
    ]
    report = evaluate(metric_rows, grade_source=grade_info["source"])
    noise = noise_floor(
        [
            {
                "pair_id": pair["pair_id"],
                "score": row["score"],
                "predicted_grade": row["predicted_grade"],
            }
            for pair, row in zip(pairs, first, strict=True)
        ],
        [
            {
                "pair_id": pair["pair_id"],
                "score": row["score"],
                "predicted_grade": row["predicted_grade"],
            }
            for pair, row in zip(pairs, second, strict=True)
        ],
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "goldeval-run",
        "goldeval_version": __version__,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scorer": scorer.name,
        "model_version": first[0]["model_version"] if first else None,
        "prompt_path": str(prompt_path),
        "prompt_version": prompt_version,
        "prompt_sha256": file_sha256(prompt_path),
        "gold_path": str(gold_path),
        "gold_sha256": file_sha256(gold_path),
        "grade_source": grade_info["source"],
        "grade_thresholds": grade_info["thresholds"],
        "noise_floor": noise,
        "metrics": report_to_dict(report),
        "records": records,
    }


def _score_one(scorer, case: dict, prompt: str) -> dict:
    try:
        return scorer.score(case, prompt)
    except ScorerError as exc:
        raise GoldsetError(f"{case['pair_id']}: {exc}") from exc


def write_run(path: Path, run: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    predictions = path.with_suffix(".predictions.jsonl")
    write_jsonl(predictions, [row["prediction"] for row in run["records"]])
    return predictions


def load_run_file(path: Path) -> dict:
    if not path.is_file():
        raise GoldsetError(f"file not found: {path}")
    if path.suffix.lower() == ".jsonl":
        raise GoldsetError(f"{path} is prediction JSONL; pass --gold to join labels")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise GoldsetError(f"{path}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("kind") != "goldeval-run":
        raise GoldsetError(f"{path} is not a goldeval run")
    if "records" not in payload:
        raise GoldsetError(f"{path} has no records")
    return payload


def run_from_predictions(predictions_path: Path, gold_path: Path) -> dict:
    """Join an external score file to the gold set. No second pass, so no noise floor."""

    predictions = load_external(predictions_path)
    pairs = load_pairs(gold_path)
    by_id = {pair["pair_id"]: pair for pair in pairs}
    unknown = [row["pair_id"] for row in predictions if row["pair_id"] not in by_id]
    if unknown:
        raise GoldsetError(f"predictions not in the gold set: {', '.join(unknown[:5])}")
    if len({row["pair_id"] for row in predictions}) != len(predictions):
        raise GoldsetError("duplicate pair_id in predictions")
    records = []
    for pred in predictions:
        pair = by_id[pred["pair_id"]]
        grader_a, grader_b = _grader_grades(pair)
        records.append(
            {
                "pair_id": pred["pair_id"],
                "candidate_id": pair["candidate_id"],
                "candidate_name": None,
                "job_id": pair["job_id"],
                "job_title": None,
                "split": pair["label_meta"]["split"],
                "employer_id": pair["label_meta"]["employer_id"],
                "gold_grade": pair["gold"]["grade"],
                "gold_score": pair["gold"].get("score"),
                "reason": pair["gold"]["reason"],
                "grader_a": grader_a,
                "grader_b": grader_b,
                "score": pred["scores"]["score"],
                "predicted_grade": pred["predicted_grade"],
                "prediction": pred,
            }
        )
    grade_info = assign_evaluated_grades(records)
    metric_rows = [
        {
            "pair_id": row["pair_id"],
            "candidate_id": row["candidate_id"],
            "split": row["split"],
            "gold_grade": row["gold_grade"],
            "gold_score": row["gold_score"],
            "evaluated_grade": row["evaluated_grade"],
            "score": row["score"],
            "reason": row["reason"],
            "grader_a": row["grader_a"],
            "grader_b": row["grader_b"],
        }
        for row in records
    ]
    report = evaluate(metric_rows, grade_source=grade_info["source"])
    model = predictions[0]["run"]["model_version"] if predictions else None
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "goldeval-run",
        "goldeval_version": __version__,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scorer": predictions[0]["run"]["scorer"] if predictions else None,
        "model_version": model,
        "prompt_path": None,
        "prompt_version": predictions[0]["run"]["prompt_version"] if predictions else None,
        "prompt_sha256": None,
        "gold_path": str(gold_path),
        "gold_sha256": file_sha256(gold_path),
        "grade_source": grade_info["source"],
        "grade_thresholds": grade_info["thresholds"],
        "noise_floor": None,
        "metrics": report_to_dict(report),
        "records": records,
    }


def resolve_run(path: Path, gold_path: Path | None) -> dict:
    if path.suffix.lower() in {".jsonl", ".csv"}:
        if gold_path is None:
            raise GoldsetError(f"{path} needs --gold so scores can be joined to labels")
        return run_from_predictions(path, gold_path)
    return load_run_file(path)
