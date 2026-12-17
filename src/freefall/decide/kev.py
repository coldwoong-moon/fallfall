"""Open-weight Kev System-1 decision model adapter (`kev[:<model>]`).

Implements TypeSafe's public System One contract (`POST /systemone`) against
a local or self-hosted Kev server (https://github.com/jaredpalmer/kev),
supporting Kev-0.8B, Kev-4B (recommended default), Kev-9B, and Kev-27B.

Like `NemotronDecider`, Kev reads text/state only (`text_only = True`), so
`SafetyGate` preserves its offline floor check on raw pixel commands.
Malformed or error responses raise `MalformedDecision` so the safety gate
fails closed rather than silently trusting an invalid reply.
"""

from __future__ import annotations

import os
from time import perf_counter

from ..config import check_base_url
from ..providers._http import client
from .base import MalformedDecision
from .jev import systemone_answers, systemone_questions
from .structured import validate

MODEL = "jaredpalmer/kev-4b"
DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"


def _calibrated_confidence(answer) -> float | None:
    if answer.confidence is not None:
        return answer.confidence
    if answer.kind == "predicate" and answer.probability is not None:
        return min(1.0, abs(2.0 * answer.probability - 1.0))
    if answer.kind == "choice" and answer.probabilities:
        ordered = sorted(answer.probabilities.values(), reverse=True)
        p1 = ordered[0]
        p2 = ordered[1] if len(ordered) > 1 else 0.0
        return min(1.0, max(0.0, p1 * 0.5 + (p1 - p2) * 0.8))
    return None


class KevDecider:
    text_only = True

    def __init__(self, model: str = MODEL, *, base_url: str = DEFAULT_BASE_URL, api_key: str | None = None):
        check_base_url("kev", base_url)
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.name = f"kev:{model}"

    async def decide(self, questions, *, text: str = "", images=(), state=None):
        if not questions:
            return []
        validate(questions)
        if images and not text and not state:
            raise ValueError("Kev reads text only and got only a screenshot")
        start = perf_counter()
        body = {
            "model": self.model,
            "state": {"text": text, "context": state or {}},
            "questions": systemone_questions(questions),
        }
        headers = {}
        key = self.api_key or os.environ.get("FREEFALL_KEV_API_KEY")
        if key:
            headers["Authorization"] = f"Bearer {key}"
        response = await client(self.base_url).post(
            f"{self.base_url}/systemone",
            json=body,
            headers=headers,
            timeout=10,
        )
        if response.status_code >= 400:
            raise MalformedDecision(f"Kev server answered HTTP {response.status_code}")
        try:
            rows = systemone_answers(questions, response.json(), self.name, start)
        except (ValueError, RecursionError):
            raise MalformedDecision("Kev server sent no usable answers") from None
        for row in rows:
            if row.confidence is None:
                row.confidence = _calibrated_confidence(row)
        return rows


def create(model: str, config) -> KevDecider:
    base_url = config.base_url("kev") or os.environ.get("FREEFALL_KEV_BASE_URL") or DEFAULT_BASE_URL
    return KevDecider(model or MODEL, base_url=base_url, api_key=config.api_key("kev"))
