import json
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from goldeval.goldset import (
    canonical_source,
    employer_splits,
    load_jobs,
    load_pairs,
    load_profiles,
    sha256_text,
    verify_sources,
)
from goldeval.rubric import derive_grade

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


@pytest.fixture(scope="module")
def bundle():
    pairs = load_pairs(DATA / "goldset.jsonl")
    candidates = load_profiles(DATA / "candidates.jsonl")
    jobs = load_jobs(DATA / "jobs.jsonl")
    verify_sources(pairs, candidates, jobs)
    return pairs, candidates, jobs


def test_three_candidates_with_about_thirty_jobs(bundle):
    pairs, candidates, _jobs = bundle
    assert len(candidates) == 3
    counts = Counter(pair["candidate_id"] for pair in pairs)
    assert set(counts) == set(candidates)
    assert all(28 <= count <= 32 for count in counts.values())
    assert {candidates[cid]["name"] for cid in candidates} == {
        "Maren Holt",
        "Adrian Cho",
        "Leona Varga",
    }


def test_every_grade_matches_the_rubric_and_the_adjudication(bundle):
    pairs, _, _ = bundle
    for pair in pairs:
        assert pair["synthetic"] is True
        assert pair["gold"]["grade"] == derive_grade(pair["gold"])
        assert pair["adjudication"]["final"] == pair["gold"]["grade"]
        assert pair["label_meta"]["blind"] is True
        assert pair["label_meta"]["rubric_version"] == "v1"


def test_graders_sometimes_disagree(bundle):
    pairs, _, _ = bundle
    mismatches = [
        pair
        for pair in pairs
        if pair["adjudication"]["labels"][0]["grade"] != pair["adjudication"]["labels"][1]["grade"]
    ]
    assert len(mismatches) >= 10
    by_candidate = Counter(pair["candidate_id"] for pair in mismatches)
    assert len(by_candidate) == 3


def test_holdout_employers_are_isolated(bundle):
    pairs, _, _ = bundle
    splits = employer_splits(pairs)
    assert all(len(found) == 1 for found in splits.values())
    holdout = {emp for emp, found in splits.items() if "holdout" in found}
    dev = {emp for emp, found in splits.items() if "dev" in found}
    assert holdout and dev
    assert holdout.isdisjoint(dev)
    assert sum(pair["label_meta"]["split"] == "holdout" for pair in pairs) >= 18


def test_hash_covers_the_full_text(bundle):
    pairs, candidates, jobs = bundle
    for pair in pairs:
        profile = candidates[pair["candidate_id"]]["text"]
        posting = jobs[pair["job_id"]]["text"]
        assert len(profile) > 400
        assert len(posting) > 200
        digest = sha256_text(canonical_source(profile, posting))
        assert digest == pair["label_meta"]["source_text_sha256"]
        assert profile in canonical_source(profile, posting)
        assert posting in canonical_source(profile, posting)


def test_onsite_and_visa_wording_do_not_become_barriers(bundle):
    pairs, _, jobs = bundle
    onsite = [
        pair
        for pair in pairs
        if "on-site" in jobs[pair["job_id"]]["text"].lower() and pair["gold"]["grade"] == "H"
    ]
    visa = [
        pair
        for pair in pairs
        if "Visa paperwork" in jobs[pair["job_id"]]["text"] and pair["gold"]["grade"] == "H"
    ]
    assert onsite and visa
    assert all(pair["gold"]["hard_barrier"] is None for pair in onsite + visa)


def test_a_core_line_can_exist_only_in_the_posting_text(bundle):
    pairs, _, jobs = bundle
    found = []
    for pair in pairs:
        job = jobs[pair["job_id"]]
        if "Core requirement:" not in job["text"]:
            continue
        assert all(not row["core"] for row in job["required"])
        assert pair["gold"]["core_absent"] is True
        found.append(pair["pair_id"])
    assert found


def test_each_candidate_can_fill_a_top_20_without_an_n(bundle):
    pairs, _, _ = bundle
    by_candidate = defaultdict(list)
    for pair in pairs:
        by_candidate[pair["candidate_id"]].append(pair["gold"]["grade"])
    for grades in by_candidate.values():
        assert sum(grade != "N" for grade in grades) >= 20
        assert set(grades) == {"H", "M", "L", "N"}


def test_tampered_grade_is_rejected(tmp_path):
    raw = (DATA / "goldset.jsonl").read_text(encoding="utf-8").splitlines()
    row = json.loads(raw[0])
    row["gold"]["grade"] = "N" if row["gold"]["grade"] != "N" else "H"
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(Exception, match="does not match the rubric"):
        load_pairs(path)
