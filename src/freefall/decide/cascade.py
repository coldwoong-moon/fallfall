"""Confidence-gated decision cascade (`cascade[:<fallback>]`).

Runs `ComputeDecider` locally first (< 1 ms, 0 tokens). Questions resolved
with calibrated confidence >= `threshold` (or risk scores that already exceed
`risk_threshold`) never hit the fallback decider. Only uncertain or visual-only
questions in a batch are forwarded to the fallback backend (`jev`, `kev`,
`nemotron`, `openai:gpt-6-luna`, or `structured:...`) and spliced back in order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from ..config import split_spec
from ..types import Frame
from .base import Answer, Decider, Question
from .compute import ComputeDecider


def _estimate_tokens(text: str, images: Sequence[Frame], n_questions: int) -> int:
    text_tokens = max(1, len(text) // 4) if text else 0
    image_tokens = 850 * len(images)
    prompt_overhead = 40 * max(1, n_questions)
    return text_tokens + image_tokens + prompt_overhead


@dataclass
class CascadeStats:
    total_questions: int = 0
    local_resolved: int = 0
    escalated: int = 0
    remote_calls: int = 0
    remote_calls_saved: int = 0
    estimated_tokens_saved: int = 0
    preflight_turns_saved: int = 0
    teacher_agreements: int = 0
    teacher_disagreements: int = 0
    local_ms_total: float = 0.0


class CascadeDecider:
    supports_local_preflight = True

    def __init__(
        self,
        fallback: Decider | None = None,
        *,
        threshold: float = 0.80,
        risk_threshold: float = 0.60,
        local: ComputeDecider | None = None,
        online_calibrate: bool = True,
    ):
        self.local = local or ComputeDecider()
        self.fallback = fallback
        self.threshold = float(threshold)
        self.risk_threshold = float(risk_threshold)
        self.online_calibrate = bool(online_calibrate)
        self.stats = CascadeStats()
        self.text_only = True if fallback is None else bool(getattr(fallback, "text_only", False))
        self.name = f"cascade:{getattr(fallback, 'name', 'remote')}" if fallback is not None else "cascade:compute"

    def _should_escalate(self, q: Question, ans: Answer, *, image_only: bool) -> bool:
        if self.fallback is None:
            return False
        if image_only and getattr(self.fallback, "text_only", False):
            return False
        if q.kind == "score" and q.name == "risk":
            top = max(1, (q.levels or 5) - 1)
            norm = (ans.score or 0.0) / top
            if norm >= self.risk_threshold:
                return False
        return (ans.confidence or 0.0) < self.threshold

    async def decide_local_only(
        self,
        questions: list[Question],
        *,
        text: str = "",
        images: Sequence[Frame] = (),
        state: dict | None = None,
    ) -> list[Answer]:
        """Run Tier-2 local ComputeDecider only without calling `fallback`."""
        if not questions:
            return []
        answers = await self.local.decide(questions, text=text, images=images, state=state)
        self.stats.local_ms_total += sum(float(a.latency_ms or 0.0) for a in answers)
        return answers

    async def decide(
        self,
        questions: list[Question],
        *,
        text: str = "",
        images: Sequence[Frame] = (),
        state: dict | None = None,
    ) -> list[Answer]:
        if not questions:
            return []
        local_answers = await self.local.decide(questions, text=text, images=images, state=state)
        self.stats.total_questions += len(questions)
        self.stats.local_ms_total += sum(float(a.latency_ms or 0.0) for a in local_answers)

        if self.fallback is None:
            self.stats.local_resolved += len(questions)
            self.stats.remote_calls_saved += 1
            self.stats.estimated_tokens_saved += _estimate_tokens(text, images, len(questions))
            return local_answers

        image_only = bool(images) and not text and not state
        pending_idx: list[int] = []
        pending_qs: list[Question] = []
        for idx, (q, ans) in enumerate(zip(questions, local_answers)):
            if self._should_escalate(q, ans, image_only=image_only):
                pending_idx.append(idx)
                pending_qs.append(q)

        local_count = len(questions) - len(pending_qs)
        self.stats.local_resolved += local_count
        if not pending_qs:
            self.stats.remote_calls_saved += 1
            self.stats.estimated_tokens_saved += _estimate_tokens(text, images, len(questions))
            return local_answers

        self.stats.escalated += len(pending_qs)
        self.stats.remote_calls += 1
        if local_count > 0:
            self.stats.estimated_tokens_saved += 40 * local_count

        remote_answers = await self.fallback.decide(pending_qs, text=text, images=images, state=state)
        if len(pending_qs) == len(questions) and not remote_answers:
            return remote_answers

        by_name = {a.name: a for a in (remote_answers or ()) if getattr(a, "name", None)}
        merged: list[Answer] = []
        for idx, q in enumerate(questions):
            if idx in pending_idx:
                rem = by_name.get(q.name)
                if rem is not None:
                    loc = local_answers[idx]
                    if (
                        q.kind == "predicate"
                        and q.name != "risk"
                        and loc.probability is not None
                        and rem.probability is not None
                    ):
                        if (loc.probability >= 0.5) == (rem.probability >= 0.5):
                            self.stats.teacher_agreements += 1
                        else:
                            self.stats.teacher_disagreements += 1
                        if self.online_calibrate:
                            self.local.apply_calibration_feedback(q.name, loc.probability, rem.probability)
                    merged.append(rem)
            else:
                merged.append(local_answers[idx])
        return merged


def create(spec_rest: str, config) -> CascadeDecider:
    spec = spec_rest.strip()
    threshold = getattr(config, "cascade_threshold", 0.80)
    risk_threshold = getattr(config, "risk_threshold", 0.60)
    if not spec or spec == "compute":
        return CascadeDecider(None, threshold=threshold, risk_threshold=risk_threshold)
    kind, _ = split_spec(spec)
    if kind == "cascade":
        raise ValueError("cascade cannot wrap itself")
    from . import get_decider

    fallback = get_decider(spec, config)
    return CascadeDecider(fallback, threshold=threshold, risk_threshold=risk_threshold)
