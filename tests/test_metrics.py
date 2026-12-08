import pytest

from goldeval.metrics import (
    apply_thresholds,
    assign_evaluated_grades,
    concordance,
    fit_thresholds,
    noise_floor,
    quadratic_kappa,
    slice_metrics,
    spearman,
)


def _row(pair_id, candidate, gold, score, split="dev", pred=None):
    return {
        "pair_id": pair_id,
        "candidate_id": candidate,
        "split": split,
        "gold_grade": gold,
        "gold_score": None,
        "score": score,
        "predicted_grade": pred,
        "evaluated_grade": pred or gold,
        "grader_a": gold,
        "grader_b": gold,
    }


def test_spearman_known_values():
    assert spearman([1, 2, 3, 4], [1, 2, 3, 4]) == pytest.approx(1)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1)
    assert spearman([1, 2, 3, 4], [1, 2, 4, 3]) == pytest.approx(0.8)


def test_quadratic_kappa_perfect_and_ordinal():
    labels = ["H", "M", "L", "N"]
    assert quadratic_kappa(labels, labels) == 1
    near = quadratic_kappa(["H"] * 4 + ["N"] * 4, ["M"] * 4 + ["L"] * 4)
    far = quadratic_kappa(["H"] * 4 + ["N"] * 4, ["N"] * 4 + ["H"] * 4)
    assert near > far


def test_concordance_ties_are_half_and_do_not_cross_candidates():
    one = [
        _row("a", "c1", "H", 3),
        _row("b", "c1", "M", 3),
        _row("c", "c1", "L", 3),
    ]
    assert concordance(one) == 0.5
    correct = [
        _row("a", "c1", "H", 3),
        _row("b", "c1", "M", 2),
    ]
    wrong = [
        _row("c", "c2", "H", 0),
        _row("d", "c2", "M", 5),
    ]
    # One correct pair and one reversed pair. Cross-candidate pairs are ignored.
    assert concordance(correct + wrong) == 0.5
    assert concordance(correct) == 1
    assert concordance(wrong) == 0


def test_list_metrics_and_optional_calibration():
    rows = [_row(f"p{i}", "c", "H" if i < 3 else "N", 100 - i) for i in range(5)]
    rows[0]["gold_score"] = 90
    rows[0]["score"] = 80
    metrics = slice_metrics(rows)
    top2 = next(item for item in metrics.at_k if item.k == 5)
    assert top2.n_count == 2
    assert metrics.calibration_mae == 10
    assert slice_metrics([{**row, "gold_score": None} for row in rows]).calibration_mae is None


def test_thresholds_are_fit_on_dev_only():
    dev = [
        _row(f"d{i}", "c", grade, score)
        for i, (grade, score) in enumerate(
            [("H", 90), ("H", 88), ("M", 70), ("M", 66), ("L", 40), ("N", 10)]
        )
    ]
    hold_a = [_row("h", "c", "H", 5, split="holdout")]
    hold_b = [_row("h", "c", "N", 95, split="holdout")]
    first = fit_thresholds(dev + hold_a)
    second = fit_thresholds(dev + hold_b)
    assert first == second
    assert first["fit_split"] == "dev"
    assigned = assign_evaluated_grades(
        [{**row, "predicted_grade": None, "evaluated_grade": None} for row in dev + hold_a]
    )
    assert assigned["source"] == "dev_thresholds"
    assert apply_thresholds(90, first["cL"], first["cM"], first["cH"]) == "H"


def test_model_grades_skip_the_fit():
    rows = [_row("a", "c", "H", 10, pred="H"), _row("b", "c", "N", 99, pred="N")]
    info = assign_evaluated_grades(rows)
    assert info["source"] == "model"
    assert info["thresholds"] is None
    assert rows[0]["evaluated_grade"] == "H"


def test_noise_floor_on_a_repeated_pass():
    first = [{"pair_id": "a", "score": 80, "predicted_grade": "H"}]
    assert noise_floor(first, first)["grade_agreement"] == 1
    assert noise_floor(first, first)["score_mae"] == 0
    flipped = [{"pair_id": "a", "score": 70, "predicted_grade": "M"}]
    noisy = noise_floor(first, flipped)
    assert noisy["grade_agreement"] == 0
    assert noisy["score_mae"] == 10
