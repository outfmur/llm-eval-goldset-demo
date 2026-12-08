"""Turn a posting and a profile into rubric dimensions.

This is the demo taxonomy, not a universal job ontology. A private matcher
that already stores function as R/A/W can skip it and call `rubric.derive_grade`
on its own dimension records.

`resolve_hard_barrier` is pair-specific: a new-grad-only role is a barrier
for someone who is not a new grad, and not a barrier for someone who is.
"""

from __future__ import annotations

from goldeval.rubric import HARD_BARRIERS, RubricError

# Symmetric adjacency. Missing keys are wrong-function against everything else.
ADJACENT: dict[str, frozenset[str]] = {
    "industrial_sales": frozenset({"account_management", "business_development"}),
    "account_management": frozenset({"industrial_sales", "business_development"}),
    "business_development": frozenset({"industrial_sales", "account_management"}),
    "ml_engineering": frozenset({"data_science", "software_engineering"}),
    "data_science": frozenset({"ml_engineering", "software_engineering"}),
    "software_engineering": frozenset({"ml_engineering", "data_science", "data_engineering"}),
    "data_engineering": frozenset({"software_engineering", "data_science"}),
}


def relate_function(candidate_function: str, job_function: str) -> str:
    if candidate_function == job_function:
        return "R"
    if job_function in ADJACENT.get(candidate_function, frozenset()):
        return "A"
    return "W"


def _norm(value: str) -> str:
    return value.strip().lower()


def skill_set(skills: list[str]) -> set[str]:
    return {_norm(str(skill)) for skill in skills}


def resolve_hard_barrier(candidate: dict, job: dict) -> str | None:
    kind = job.get("hard_barrier")
    if not kind:
        return None
    if kind not in HARD_BARRIERS:
        raise RubricError(f"unknown hard barrier {kind!r}; location and visa are not barriers")
    if kind == "new_grad_only":
        return None if candidate.get("new_grad") else "new_grad_only"
    if kind == "clearance":
        return None if candidate.get("clearance") else "clearance"
    if kind == "statutory_licence":
        needed = _norm(str(job.get("licence") or ""))
        held = {_norm(str(item)) for item in candidate.get("licences") or []}
        if needed and needed in held:
            return None
        return "statutory_licence"
    needed = _norm(str(job.get("language") or ""))
    held = {_norm(str(item)) for item in candidate.get("languages") or []}
    if needed and needed in held:
        return None
    return "working_language"


def required_coverage(skills: set[str], required: list[dict]) -> tuple[int, int, bool]:
    """Return met, total, and whether a structured core item is missing."""

    met = 0
    core_absent = False
    for row in required:
        name = _norm(str(row["item"]))
        if name in skills:
            met += 1
        elif row.get("core"):
            core_absent = True
    return met, len(required), core_absent
