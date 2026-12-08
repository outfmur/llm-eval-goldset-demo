"""The checked-in prompts have to tell the per-candidate story on this fixture."""

import json
from pathlib import Path

from goldeval.compare import compare_records
from goldeval.runner import execute

ROOT = Path(__file__).resolve().parents[1]


def _run(prompt: str):
    return execute(
        gold_path=ROOT / "data" / "goldset.jsonl",
        candidate_path=ROOT / "data" / "candidates.jsonl",
        job_path=ROOT / "data" / "jobs.jsonl",
        prompt_path=ROOT / "prompts" / prompt,
        scorer_name="heuristic",
    )


def test_v1_helps_one_candidate_and_the_gate_still_fails():
    baseline = _run("v2.txt")
    new = _run("v1.txt")
    result = compare_records(
        baseline["records"],
        new["records"],
        baseline_label="v2",
        new_label="v1",
    )
    by_id = {row.candidate_id: row for row in result.candidates}
    assert by_id["c-sales"].delta > 0.03
    assert by_id["c-sales"].n_in_top20 == 0
    assert not by_id["c-sales"].failed
    assert by_id["c-ml"].concordance_regression
    assert by_id["c-ml"].n_in_top20 >= 1
    assert by_id["c-grad"].n_regression
    assert result.failed
    # The rubric stand-in keeps gold N out of every top-20.
    for row in result.candidates:
        ordered = sorted(
            [rec for rec in baseline["records"] if rec["candidate_id"] == row.candidate_id],
            key=lambda rec: (-rec["score"], rec["pair_id"]),
        )
        assert sum(rec["gold_grade"] == "N" for rec in ordered[:20]) == 0


def test_checked_in_baseline_matches_a_fresh_v2_run():
    fresh = _run("v2.txt")
    stored = json.loads((ROOT / "runs" / "baseline-heuristic-v2.json").read_text(encoding="utf-8"))
    fresh_scores = [
        (row["pair_id"], row["score"], row["predicted_grade"]) for row in fresh["records"]
    ]
    stored_scores = [
        (row["pair_id"], row["score"], row["predicted_grade"]) for row in stored["records"]
    ]
    assert fresh_scores == stored_scores
