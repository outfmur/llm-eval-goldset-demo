"""Checkable interview-likelihood rubric.

The prose version is `docs/rubric.md`. `derive_grade` / `explain` are the
rules a label must satisfy: same dimensions, same grade.

Preferred items are ignored. Location and visa are not dimensions and are
rejected if someone tries to store them as a hard barrier.
"""

from __future__ import annotations

from dataclasses import dataclass

GRADES: tuple[str, ...] = ("N", "L", "M", "H")
ORDINAL: dict[str, int] = {grade: index for index, grade in enumerate(GRADES)}
GOOD_GRADES: frozenset[str] = frozenset({"H", "M"})
HARD_BARRIERS: frozenset[str] = frozenset(
    {"clearance", "statutory_licence", "working_language", "new_grad_only"}
)
RUBRIC_VERSION = "v1"


class RubricError(ValueError):
    """A dimension record is not one this rubric can grade."""


@dataclass(frozen=True)
class Decision:
    grade: str
    regular_gaps: int
    big_gaps: int
    notes: tuple[str, ...]

    @property
    def reason(self) -> str:
        return " ".join(self.notes)


def parse_ratio(value: object, *, field: str) -> tuple[int, int]:
    if not isinstance(value, str) or value.count("/") != 1:
        raise RubricError(f"{field} must look like 'met/total'")
    met_s, total_s = value.split("/", 1)
    if not met_s.isdigit() or not total_s.isdigit():
        raise RubricError(f"{field} must look like 'met/total'")
    met, total = int(met_s), int(total_s)
    if total < 1:
        raise RubricError(f"{field} total must be at least 1")
    if met > total:
        raise RubricError(f"{field} has met greater than total")
    return met, total


def years_short_fraction(required: int | None, held: int) -> float | None:
    """Fraction of a stated years requirement the person is short of.

    ``None`` means the posting states no years requirement. ``0`` means the
    requirement is met. The 50% line is applied later, inside `explain`.
    """

    if required is None:
        return None
    if isinstance(required, bool) or not isinstance(required, int) or required < 0:
        raise RubricError("years required must be a non-negative integer or null")
    if isinstance(held, bool) or not isinstance(held, int) or held < 0:
        raise RubricError("years held must be a non-negative integer")
    if required == 0 or held >= required:
        return 0.0
    return (required - held) / required


def derive_grade(dimensions: dict) -> str:
    return explain(dimensions).grade


def explain(dimensions: dict) -> Decision:
    """Apply the frozen decision order and return the grade plus why."""

    function = dimensions.get("function")
    if function not in {"R", "A", "W"}:
        raise RubricError("function must be R, A, or W")

    barrier = dimensions.get("hard_barrier", None)
    if barrier is not None and barrier not in HARD_BARRIERS:
        raise RubricError(f"unknown hard barrier {barrier!r}; location and visa are not barriers")

    step = dimensions.get("level_step", None)
    if step is not None and (isinstance(step, bool) or not isinstance(step, int)):
        raise RubricError("level_step must be an integer or null")

    years = dimensions.get("years_short", None)
    if years is not None:
        if isinstance(years, bool) or not isinstance(years, (int, float)):
            raise RubricError("years_short must be a number or null")
        years = float(years)
        if years < 0 or years > 1:
            raise RubricError("years_short must be between 0 and 1")

    met, total = parse_ratio(dimensions.get("required"), field="required")
    unmet = total - met
    core_absent = bool(dimensions.get("core_absent"))
    if core_absent and unmet < 1:
        raise RubricError("core_absent requires at least one unmet required item")

    # Preferred is part of the record and must not affect the branch taken.
    if barrier is not None:
        label = str(barrier).replace("_", " ")
        return Decision("N", 0, 0, (f"Hard barrier: {label}.",))
    if function == "W":
        return Decision("N", 0, 0, ("Wrong function for this candidate.",))

    notes: list[str] = []
    big = 0
    gaps = 0
    if function == "A":
        big += 1
        notes.append("Adjacent function counts as a big gap.")
    else:
        notes.append("Function is on target.")

    level_penalized = False
    if step is None:
        notes.append("No level signal.")
    elif step >= 2 or step <= -3:
        big += 1
        level_penalized = True
        notes.append(f"Level step {step:+d} is a big gap.")
    elif step in (1, -2):
        gaps += 1
        level_penalized = True
        notes.append(f"Level step {step:+d} is a gap.")
    elif step == 0:
        notes.append("Level step 0 is comparable.")
    else:
        notes.append(f"Level step {step:+d} is comparable.")

    if level_penalized:
        notes.append("Years are not counted separately from level.")
    elif years is None or years == 0:
        notes.append("Years are not a gap.")
    elif years >= 0.5:
        big += 1
        notes.append(f"Years short by {years:.0%}, which is a big gap.")
    else:
        gaps += 1
        notes.append(f"Years short by {years:.0%}, which is a gap.")

    if core_absent:
        big += 1
        unmet -= 1
        notes.append("A core required item is absent, which is a big gap.")
    if unmet >= 2:
        gaps += 2
        notes.append(f"{unmet} required items unmet, counted as two gaps.")
    elif unmet == 1:
        gaps += 1
        notes.append("One required item is unmet.")
    else:
        notes.append("Every counted required item is met.")
    notes.append("Preferred items do not change the grade.")

    if big >= 1 or gaps >= 2:
        grade = "L"
    elif gaps == 1:
        grade = "M"
    else:
        grade = "H"
    return Decision(grade, gaps, big, tuple(notes))


def is_good(grade: str) -> bool:
    return grade in GOOD_GRADES
