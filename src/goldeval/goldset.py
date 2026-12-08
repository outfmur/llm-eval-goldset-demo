"""Load the gold file and the profile/posting texts it hashes.

Prediction code never receives the gold grade. Callers that need labels
join them after scoring.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from goldeval.errors import GoldsetError
from goldeval.rubric import GRADES, RUBRIC_VERSION, RubricError, derive_grade, parse_ratio

PAIR_KEYS = ("pair_id", "candidate_id", "job_id", "gold", "label_meta", "adjudication")
GOLD_KEYS = (
    "grade",
    "function",
    "level_step",
    "required",
    "core_absent",
    "preferred",
    "hard_barrier",
    "years_short",
    "reason",
)


def canonical_source(candidate_text: str, job_text: str) -> str:
    """Full, untruncated texts. The gold hash is over this exact string."""

    return candidate_text.rstrip() + "\n\n---\n\n" + job_text.rstrip() + "\n"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise GoldsetError(f"file not found: {path}")
    rows: list[dict] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise GoldsetError(f"{path}:{line_no}: {exc}") from exc
        if not isinstance(row, dict):
            raise GoldsetError(f"{path}:{line_no}: expected a JSON object")
        row["_line"] = line_no
        rows.append(row)
    if not rows:
        raise GoldsetError(f"{path} is empty")
    return rows


def _require_keys(row: dict, keys: tuple[str, ...], *, where: str) -> None:
    missing = [key for key in keys if key not in row]
    if missing:
        raise GoldsetError(f"{where} missing {', '.join(missing)}")


def load_profiles(path: Path) -> dict[str, dict]:
    rows = read_jsonl(path)
    out: dict[str, dict] = {}
    for row in rows:
        cid = row.get("candidate_id")
        if not isinstance(cid, str) or not cid:
            raise GoldsetError(f"{path}:{row['_line']}: candidate_id is required")
        if cid in out:
            raise GoldsetError(f"duplicate candidate_id {cid}")
        if not isinstance(row.get("text"), str) or len(row["text"].strip()) < 80:
            raise GoldsetError(f"{cid}: profile text is missing")
        out[cid] = row
    return out


def load_jobs(path: Path) -> dict[str, dict]:
    rows = read_jsonl(path)
    out: dict[str, dict] = {}
    for row in rows:
        jid = row.get("job_id")
        if not isinstance(jid, str) or not jid:
            raise GoldsetError(f"{path}:{row['_line']}: job_id is required")
        if jid in out:
            raise GoldsetError(f"duplicate job_id {jid}")
        if not isinstance(row.get("text"), str) or len(row["text"].strip()) < 80:
            raise GoldsetError(f"{jid}: posting text is missing")
        out[jid] = row
    return out


def _check_preferred(value: object, *, where: str) -> None:
    if value is None:
        return
    try:
        parse_ratio(value, field="preferred")
    except RubricError as exc:
        raise GoldsetError(f"{where}: {exc}") from exc


def load_pairs(path: Path) -> list[dict]:
    """Load gold pairs and refuse a grade that disagrees with the rubric."""

    rows = read_jsonl(path)
    seen: set[str] = set()
    pairs: list[dict] = []
    for row in rows:
        where = f"{path}:{row['_line']}"
        _require_keys(row, PAIR_KEYS, where=where)
        pair_id = row["pair_id"]
        if not isinstance(pair_id, str) or not pair_id:
            raise GoldsetError(f"{where}: pair_id is required")
        if pair_id in seen:
            raise GoldsetError(f"duplicate pair_id {pair_id}")
        seen.add(pair_id)
        gold = row["gold"]
        if not isinstance(gold, dict):
            raise GoldsetError(f"{where}: gold must be an object")
        _require_keys(gold, GOLD_KEYS, where=where)
        if gold["grade"] not in GRADES:
            raise GoldsetError(f"{where}: grade {gold['grade']!r} is not H/M/L/N")
        _check_preferred(gold.get("preferred"), where=where)
        if not isinstance(gold.get("reason"), str) or not gold["reason"].strip():
            raise GoldsetError(f"{where}: reason is required")
        try:
            derived = derive_grade(gold)
        except RubricError as exc:
            raise GoldsetError(f"{where}: {exc}") from exc
        if derived != gold["grade"]:
            raise GoldsetError(
                f"{where}: gold grade {gold['grade']} does not match the rubric ({derived})"
            )
        meta = row["label_meta"]
        if not isinstance(meta, dict):
            raise GoldsetError(f"{where}: label_meta must be an object")
        if meta.get("rubric_version") != RUBRIC_VERSION:
            raise GoldsetError(f"{where}: rubric_version must be {RUBRIC_VERSION}")
        if meta.get("blind") is not True:
            raise GoldsetError(f"{where}: blind must be true")
        if meta.get("split") not in {"dev", "holdout"}:
            raise GoldsetError(f"{where}: split must be dev or holdout")
        if not isinstance(meta.get("employer_id"), str) or not meta["employer_id"]:
            raise GoldsetError(f"{where}: employer_id is required")
        digest = meta.get("source_text_sha256")
        if not isinstance(digest, str) or len(digest) != 64:
            raise GoldsetError(f"{where}: source_text_sha256 must be a sha256 hex digest")
        adj = row["adjudication"]
        if not isinstance(adj, dict):
            raise GoldsetError(f"{where}: adjudication must be an object")
        labels = adj.get("labels")
        if not isinstance(labels, list) or len(labels) != 2:
            raise GoldsetError(f"{where}: adjudication.labels must hold two graders")
        graders = []
        for label in labels:
            if not isinstance(label, dict):
                raise GoldsetError(f"{where}: grader label must be an object")
            if label.get("grade") not in GRADES:
                raise GoldsetError(f"{where}: grader grade is invalid")
            if not isinstance(label.get("grader"), str) or not label["grader"]:
                raise GoldsetError(f"{where}: grader name is required")
            graders.append(label["grader"])
        if len(set(graders)) != 2:
            raise GoldsetError(f"{where}: the two graders must be different people")
        if adj.get("final") != gold["grade"]:
            raise GoldsetError(f"{where}: adjudication.final must equal gold.grade")
        pairs.append(row)
    return pairs


def verify_sources(pairs: list[dict], candidates: dict[str, dict], jobs: dict[str, dict]) -> None:
    """Confirm every label still points at the full text that was graded."""

    for pair in pairs:
        cid = pair["candidate_id"]
        jid = pair["job_id"]
        if cid not in candidates:
            raise GoldsetError(f"{pair['pair_id']}: unknown candidate {cid}")
        if jid not in jobs:
            raise GoldsetError(f"{pair['pair_id']}: unknown job {jid}")
        text = canonical_source(candidates[cid]["text"], jobs[jid]["text"])
        digest = sha256_text(text)
        stored = pair["label_meta"]["source_text_sha256"]
        if digest != stored:
            raise GoldsetError(
                f"{pair['pair_id']}: source hash does not match the stored profile and posting"
            )


def employer_splits(pairs: list[dict]) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for pair in pairs:
        employer = pair["label_meta"]["employer_id"]
        found.setdefault(employer, set()).add(pair["label_meta"]["split"])
    return found
