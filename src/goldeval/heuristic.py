"""Deterministic stand-ins selected by a MOCK_EMPHASIS line in the prompt.

`lexical` follows prompts/v1.txt: requirement and preferred overlap, an on-site
penalty, and a core line read from the posting text. It does not emit a grade.

`rubric` follows the structured fields on the posting and profile and calls
`derive_grade`. It does not reread prose, so a core requirement that exists
only in the posting text is invisible to it. A hosted model sent prompts/v2.txt
is asked to read that text; this stand-in does not, which is why the two
policies can trade wins across candidates.
"""

from __future__ import annotations

import re

from goldeval.dimensions import (
    relate_function,
    required_coverage,
    resolve_hard_barrier,
    skill_set,
)
from goldeval.errors import ScorerError
from goldeval.rubric import derive_grade, years_short_fraction

_CORE_LINE = re.compile(r"core requirement:\s*([^\n.]+)", re.IGNORECASE)
_GRADE_BASE = {"H": 86, "M": 66, "L": 44, "N": 14}


def policy_from_prompt(prompt: str) -> str:
    for line in prompt.splitlines():
        stripped = line.strip()
        if stripped.upper().startswith("MOCK_EMPHASIS:"):
            policy = stripped.split(":", 1)[1].strip().lower()
            if policy not in {"lexical", "rubric"}:
                raise ScorerError(f"unknown MOCK_EMPHASIS {policy!r}")
            return policy
    raise ScorerError("prompt is missing a MOCK_EMPHASIS line (lexical or rubric)")


def strip_mock_directive(prompt: str) -> str:
    kept = [
        line
        for line in prompt.splitlines()
        if not line.strip().upper().startswith("MOCK_EMPHASIS:")
    ]
    return "\n".join(kept).strip() + "\n"


def _hit(skills: set[str], items: list[str]) -> float:
    if not items:
        return 1.0
    got = sum(1 for item in items if item.strip().lower() in skills)
    return got / len(items)


def _clamp(score: float) -> int:
    return max(0, min(100, int(round(score))))


class HeuristicScorer:
    name = "heuristic"

    def __init__(self, policy: str):
        if policy not in {"lexical", "rubric"}:
            raise ScorerError(f"unknown heuristic policy {policy!r}")
        self.policy = policy

    @property
    def model_version(self) -> str:
        return f"heuristic-{self.policy}@1"

    def score(self, case: dict, prompt: str) -> dict:
        policy = policy_from_prompt(prompt)
        if policy != self.policy:
            # The prompt is the source of truth so a file edit changes the run.
            self.policy = policy
        if policy == "lexical":
            return self._lexical(case)
        return self._rubric(case)

    def _rubric(self, case: dict) -> dict:
        candidate = case["candidate"]
        job = case["job"]
        skills = skill_set(candidate.get("skills") or [])
        required = job.get("required") or []
        if not required:
            raise ScorerError(f"{case['pair_id']}: posting has no required items")
        met, total, core_absent = required_coverage(skills, required)
        dimensions = {
            "function": relate_function(candidate["function"], job["function"]),
            "level_step": int(job["level"]) - int(candidate["level"]),
            "required": f"{met}/{total}",
            "core_absent": core_absent,
            "hard_barrier": resolve_hard_barrier(candidate, job),
            "years_short": years_short_fraction(job.get("years_required"), int(candidate["years"])),
            "preferred": None,
        }
        grade = derive_grade(dimensions)
        hit = met / total
        score = _clamp(_GRADE_BASE[grade] + round(10 * hit))
        return {
            "score": score,
            "predicted_grade": grade,
            "extras": {"required_hit": round(hit, 4)},
            "model_version": "heuristic-rubric@1",
        }

    def _lexical(self, case: dict) -> dict:
        candidate = case["candidate"]
        job = case["job"]
        skills = skill_set(candidate.get("skills") or [])
        required = [row["item"] for row in job.get("required") or []]
        preferred = list(job.get("preferred") or [])
        if not required:
            raise ScorerError(f"{case['pair_id']}: posting has no required items")
        req_hit = _hit(skills, required)
        extras = {"required_hit": round(req_hit, 4)}
        if preferred:
            pref_hit = _hit(skills, preferred)
            raw = 100 * (0.75 * req_hit + 0.25 * pref_hit)
            extras["preferred_hit"] = round(pref_hit, 4)
        else:
            raw = 100 * req_hit
        posting = job.get("text") or ""
        profile = candidate.get("text") or ""
        if "on-site" in posting.lower() and "open to remote" in profile.lower():
            raw -= 18
        match = _CORE_LINE.search(posting)
        if match and match.group(1).strip().lower() not in skills:
            raw -= 40
        return {
            "score": _clamp(raw),
            "predicted_grade": None,
            "extras": extras,
            "model_version": "heuristic-lexical@1",
        }
