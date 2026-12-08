import pytest

from goldeval.rubric import HARD_BARRIERS, RubricError, derive_grade


def _dims(**overrides):
    base = {
        "function": "R",
        "level_step": 0,
        "required": "4/4",
        "core_absent": False,
        "preferred": "0/3",
        "hard_barrier": None,
        "years_short": 0.0,
    }
    base.update(overrides)
    return base


def test_clear_case_is_h_and_preferred_is_ignored():
    assert derive_grade(_dims(level_step=-1, preferred="0/3")) == "H"
    assert derive_grade(_dims(level_step=-1, preferred="4/4")) == "H"


def test_level_gap_does_not_double_count_years():
    # Job is one level above the person, and years are also short.
    # Level already counted, so this stays one gap.
    assert derive_grade(_dims(level_step=1, required="3/3", years_short=0.4)) == "M"
    assert derive_grade(_dims(level_step=1, required="3/3", years_short=0.8)) == "M"


def test_years_still_count_when_level_is_comparable():
    assert derive_grade(_dims(years_short=0.25, required="5/5")) == "M"
    # One level above the job is not a level penalty, so a large years gap stands.
    assert derive_grade(_dims(level_step=-1, years_short=0.8, required="3/3")) == "L"


def test_adjacent_function_is_a_big_gap():
    assert derive_grade(_dims(function="A")) == "L"


def test_two_unmet_requirements_are_l():
    assert derive_grade(_dims(required="2/4")) == "L"


def test_missing_core_is_l_and_not_double_counted_into_n():
    assert derive_grade(_dims(required="2/3", core_absent=True)) == "L"


def test_far_level_steps():
    assert derive_grade(_dims(level_step=2)) == "L"
    assert derive_grade(_dims(level_step=-2, required="3/3")) == "M"
    assert derive_grade(_dims(level_step=-3)) == "L"


def test_two_regular_gaps_are_l():
    assert derive_grade(_dims(level_step=-2, required="2/3")) == "L"


def test_barriers_and_wrong_function_are_n():
    for barrier in HARD_BARRIERS:
        assert derive_grade(_dims(hard_barrier=barrier)) == "N"
    assert derive_grade(_dims(function="W")) == "N"


def test_location_and_visa_are_not_barriers():
    with pytest.raises(RubricError):
        derive_grade(_dims(hard_barrier="location"))
    with pytest.raises(RubricError):
        derive_grade(_dims(hard_barrier="visa"))


def test_core_absent_without_an_unmet_item_is_rejected():
    with pytest.raises(RubricError):
        derive_grade(_dims(required="3/3", core_absent=True))
