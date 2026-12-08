import pytest

from goldeval.compare import compare_records
from goldeval.errors import GoldsetError


def _jobs(candidate, grades, scores):
    rows = []
    for index, (grade, score) in enumerate(zip(grades, scores, strict=True)):
        rows.append(
            {
                "pair_id": f"{candidate}-{index:02d}",
                "candidate_id": candidate,
                "gold_grade": grade,
                "score": score,
            }
        )
    return rows


def test_gate_passes_a_candidate_it_helps_and_fails_the_one_it_hurts():
    # No gold N on the first two slates, so top-20 cannot trip on them.
    grades = ["H", "H", "M", "L"]
    help_base = _jobs("c-help", grades, [1, 1, 1, 1])
    help_new = _jobs("c-help", grades, [40, 30, 20, 10])
    hurt_base = _jobs("c-hurt", grades, [40, 30, 20, 10])
    hurt_new = _jobs("c-hurt", grades, [1, 1, 1, 1])
    # 21 non-N jobs plus one N. A correct ranking keeps N out of the top 20.
    wide = ["H"] * 21 + ["N"]
    n_base = _jobs("c-n", wide, [50] * 21 + [1])
    n_new = _jobs("c-n", wide, [50] * 21 + [99])
    result = compare_records(
        help_base + hurt_base + n_base,
        help_new + hurt_new + n_new,
        baseline_label="base",
        new_label="new",
    )
    by_id = {row.candidate_id: row for row in result.candidates}
    assert by_id["c-help"].delta > 0
    assert not by_id["c-help"].failed
    assert by_id["c-hurt"].concordance_regression
    assert by_id["c-n"].n_regression
    assert by_id["c-n"].n_in_top20 == 1
    assert result.failed
    # The helped candidate's gain is real even though the gate fails.
    assert by_id["c-help"].new_concordance > by_id["c-help"].baseline_concordance


def test_identical_rankings_pass():
    extra = _jobs("c2", ["H"] * 20 + ["N"], [50] * 20 + [1])
    long_grades = ["H"] * 16 + ["M"] * 4 + ["L"] * 2 + ["N"] * 2
    long_scores = list(range(len(long_grades), 0, -1))
    long = _jobs("c-long", long_grades, long_scores)
    result = compare_records(
        long + extra,
        long + extra,
        baseline_label="same",
        new_label="same",
    )
    assert not result.failed


def test_label_changes_are_not_a_scorer_regression():
    base = _jobs("c", ["H", "M"], [2, 1])
    new = _jobs("c", ["H", "L"], [2, 1])
    with pytest.raises(GoldsetError, match="label change"):
        compare_records(base, new, baseline_label="a", new_label="b")
