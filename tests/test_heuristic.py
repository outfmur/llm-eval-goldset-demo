from pathlib import Path

from goldeval.heuristic import HeuristicScorer, policy_from_prompt, strip_mock_directive

ROOT = Path(__file__).resolve().parents[1]


def _person(**extra):
    person = {
        "function": "software_engineering",
        "level": 2,
        "years": 5,
        "new_grad": False,
        "clearance": False,
        "licences": [],
        "languages": ["English"],
        "skills": ["python", "java", "sql"],
        "text": "Writes python, java, and sql. Not open to remote.",
    }
    person.update(extra)
    return person


def _job(**extra):
    job = {
        "function": "software_engineering",
        "level": 2,
        "years_required": 4,
        "required": [
            {"item": "python", "core": False},
            {"item": "java", "core": False},
            {"item": "sql", "core": False},
        ],
        "preferred": [],
        "hard_barrier": None,
        "licence": None,
        "language": None,
        "text": "Required: python, java, sql.\nPreferred: none.\nThe desk is in Duluth.\n",
    }
    job.update(extra)
    return job


def _case(person, job):
    return {"pair_id": "p", "candidate": person, "job": job}


def test_prompt_files_select_the_two_policies():
    assert (
        policy_from_prompt((ROOT / "prompts" / "v1.txt").read_text(encoding="utf-8")) == "lexical"
    )
    assert policy_from_prompt((ROOT / "prompts" / "v2.txt").read_text(encoding="utf-8")) == "rubric"
    stripped = strip_mock_directive((ROOT / "prompts" / "v2.txt").read_text(encoding="utf-8"))
    assert "MOCK_EMPHASIS" not in stripped
    assert "Hard barrier" in stripped


def test_rubric_policy_emits_h_and_ignores_a_text_only_core_line():
    job = _job(
        text=(
            "Required: python, java, sql.\n"
            "Core requirement: plant safety reviews.\n"
            "Preferred: none.\n"
        )
    )
    scored = HeuristicScorer("rubric").score(_case(_person(), job), "MOCK_EMPHASIS: rubric\n")
    assert scored["predicted_grade"] == "H"
    assert scored["score"] >= 80


def test_lexical_policy_penalizes_the_same_core_line_and_skips_clearance():
    prompt = "MOCK_EMPHASIS: lexical\n"
    plain = _job()
    core = _job(
        text=(
            "Required: python, java, sql.\n"
            "Core requirement: plant safety reviews.\n"
            "Preferred: none.\n"
        )
    )
    lexical = HeuristicScorer("lexical")
    plain_score = lexical.score(_case(_person(), plain), prompt)["score"]
    core_score = lexical.score(_case(_person(), core), prompt)["score"]
    assert core_score <= plain_score - 40
    cleared = _job(hard_barrier="clearance", text=plain["text"])
    cleared_score = lexical.score(_case(_person(), cleared), prompt)
    assert cleared_score["predicted_grade"] is None
    assert cleared_score["score"] == plain_score
    rubric = HeuristicScorer("rubric").score(_case(_person(), cleared), "MOCK_EMPHASIS: rubric\n")
    assert rubric["predicted_grade"] == "N"


def test_onsite_penalty_requires_the_profile_phrase():
    prompt = "MOCK_EMPHASIS: lexical\n"
    job = _job(text="On-site in Tulsa.\nRequired: python, java, sql.\n")
    remote = _person(text="Based in Toronto and open to remote work.")
    local = _person(text="Based in Tulsa.")
    lexical = HeuristicScorer("lexical")
    assert (
        lexical.score(_case(remote, job), prompt)["score"]
        < lexical.score(_case(local, job), prompt)["score"]
    )


def test_scorer_does_not_read_a_gold_field_stashed_on_the_case():
    case = _case(_person(), _job())
    case["gold_grade"] = "N"
    case["candidate"]["gold_grade"] = "N"
    scored = HeuristicScorer("rubric").score(case, "MOCK_EMPHASIS: rubric\n")
    assert scored["predicted_grade"] == "H"
