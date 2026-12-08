import json

import pytest

from goldeval.errors import ScorerError
from goldeval.llm import ChatCompletionsScorer, parse_model_output, render_case


def test_parse_fenced_json_and_null_grade():
    score, grade = parse_model_output('```json\n{"score": 81, "grade": "H"}\n```')
    assert (score, grade) == (81, "H")
    score, grade = parse_model_output('note {"score": 40, "grade": null}')
    assert (score, grade) == (40, None)


def test_parse_rejects_an_unknown_grade():
    with pytest.raises(ScorerError):
        parse_model_output('{"score": 10, "grade": "strong"}')


def test_render_is_the_full_text_and_not_the_label():
    case = {
        "job": {"text": "POSTING-BODY-UNTRUNCATED"},
        "candidate": {"text": "PROFILE-BODY-UNTRUNCATED", "gold_grade": "N"},
    }
    rendered = render_case(case)
    assert "POSTING-BODY-UNTRUNCATED" in rendered
    assert "PROFILE-BODY-UNTRUNCATED" in rendered
    assert "gold_grade" not in rendered


def test_retry_on_429_then_parse():
    calls = {"n": 0, "slept": 0, "system": ""}

    def transport(url, headers, payload, timeout):
        calls["n"] += 1
        calls["system"] = payload["messages"][0]["content"]
        assert url == "http://scorer.example/v1/chat/completions"
        assert headers["Authorization"] == "Bearer secret"
        assert payload["messages"][1]["content"].startswith("JOB POSTING")
        assert "secret" not in json.dumps(payload)
        if calls["n"] == 1:
            raise ScorerError("HTTP 429 from chat completions: slow down")
        return {"choices": [{"message": {"content": '{"score": 70, "grade": "M"}'}}]}

    scorer = ChatCompletionsScorer(
        base_url="http://scorer.example/v1/",
        api_key="secret",
        model="fixture-model",
        transport=transport,
        sleeper=lambda _seconds: calls.__setitem__("slept", calls["slept"] + 1),
    )
    case = {"job": {"text": "job"}, "candidate": {"text": "person"}, "pair_id": "p"}
    scored = scorer.score(case, "MOCK_EMPHASIS: rubric\nBe careful.\n")
    assert scored["predicted_grade"] == "M"
    assert scored["score"] == 70
    assert calls["n"] == 2
    assert calls["slept"] == 1
    assert "MOCK_EMPHASIS" not in calls["system"]
    assert "Be careful." in calls["system"]
