"""Optional chat-completions scorer.

The transport is injectable so tests never open a socket. The gold grade is
not part of the request: the user message is the posting and the profile only.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable

from goldeval.errors import ScorerError
from goldeval.heuristic import strip_mock_directive
from goldeval.rubric import GRADES

Transport = Callable[[str, dict, dict, float], dict]
Sleeper = Callable[[float], None]


def render_case(case: dict) -> str:
    job = case["job"]["text"].rstrip()
    profile = case["candidate"]["text"].rstrip()
    return f"JOB POSTING\n{job}\n\nCANDIDATE PROFILE\n{profile}\n"


def parse_model_output(content: str) -> tuple[int, str | None]:
    text = content.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    else:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ScorerError("model output did not contain a JSON object")
        text = text[start : end + 1]
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ScorerError("model output was not valid JSON") from exc
    if not isinstance(payload, dict) or "score" not in payload:
        raise ScorerError("model JSON is missing score")
    score = payload["score"]
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ScorerError("model score is not a number")
    score_i = int(round(float(score)))
    if score_i < 0 or score_i > 100:
        raise ScorerError("model score is outside 0-100")
    grade = payload.get("grade")
    if grade is None or grade == "":
        return score_i, None
    if not isinstance(grade, str):
        raise ScorerError("model grade is not a string")
    grade = grade.strip().upper()
    if grade not in GRADES:
        raise ScorerError(f"model grade {grade!r} is not H, M, L, or N")
    return score_i, grade


def _message_text(choice: dict) -> str:
    content = choice.get("message", {}).get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                parts.append(str(part.get("text") or ""))
        return "".join(parts)
    raise ScorerError("model response did not include message content")


def urllib_transport(url: str, headers: dict, payload: dict, timeout: float) -> dict:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:300]
        raise ScorerError(f"HTTP {exc.code} from chat completions: {body}") from exc
    except urllib.error.URLError as exc:
        raise ScorerError(f"chat completions request failed: {exc.reason}") from exc


class ChatCompletionsScorer:
    """One case per request. Sequential on purpose: small gold sets, visible failures."""

    name = "openai"

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 60,
        transport: Transport | None = None,
        sleeper: Sleeper | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.transport = transport or urllib_transport
        self.sleeper = sleeper or time.sleep

    @property
    def model_version(self) -> str:
        return self.model

    def score(self, case: dict, prompt: str) -> dict:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 400,
            "messages": [
                {"role": "system", "content": strip_mock_directive(prompt)},
                {"role": "user", "content": render_case(case)},
            ],
        }
        body = self._post(url, headers, payload)
        try:
            content = _message_text(body["choices"][0])
        except (KeyError, IndexError, TypeError) as exc:
            raise ScorerError("chat completions response had no choices") from exc
        score, grade = parse_model_output(content)
        return {
            "score": score,
            "predicted_grade": grade,
            "extras": {},
            "model_version": self.model,
        }

    def _post(self, url: str, headers: dict, payload: dict) -> dict:
        last: ScorerError | None = None
        for attempt in (1, 2):
            try:
                return self.transport(url, headers, payload, self.timeout)
            except ScorerError as exc:
                last = exc
                retry = "HTTP 429" in str(exc) or "HTTP 5" in str(exc)
                if attempt == 1 and retry:
                    self.sleeper(0.5)
                    continue
                raise
        raise last or ScorerError("chat completions request failed")


def config_from_env(env: dict[str, str] | None = None) -> tuple[str, str, str]:
    source = os.environ if env is None else env
    base = source.get("GOLDEVAL_BASE_URL", "").strip()
    key = source.get("GOLDEVAL_API_KEY", "").strip() or source.get("OPENAI_API_KEY", "").strip()
    model = source.get("GOLDEVAL_MODEL", "").strip()
    missing = [
        name
        for name, value in (
            ("GOLDEVAL_BASE_URL", base),
            ("GOLDEVAL_API_KEY", key),
            ("GOLDEVAL_MODEL", model),
        )
        if not value
    ]
    if missing:
        raise ScorerError(
            "missing "
            + ", ".join(missing)
            + " (GOLDEVAL_API_KEY may also be supplied as OPENAI_API_KEY)"
        )
    return base, key, model
