"""Calibrated local compute ML decider (`--decider compute`).

Replaces autoregressive LLM calls for bounded System-1 questions
(`addressed_to_agent`, `intent_complete`, `target`, `step_done`,
`needs_replan`, `risk`) using deterministic feature engineering, character
n-gram + token similarity, temperature-calibrated logistic/softmax heads, and
lightweight Pillow frame change features.

Every answer reports a calibrated `confidence` in [0, 1] so `CascadeDecider`
can resolve high-confidence decisions locally in < 1 ms at zero token cost and
escalate only genuinely ambiguous or visual-only edge cases.

Safety invariant: `risk` never scores below `freefall.decide.local.risk_level`.
"""

from __future__ import annotations

import io
import json
import math
import re
import time
from collections import Counter
from typing import Any, Sequence

from PIL import Image

from ..capture.gate import diff_score, thumbnail
from ..types import Frame
from . import local as heuristic
from .base import Answer, Question
from .ml_model import TrainedModelBundle, load_default_bundle, strip_prompt_wrappers

_WORD_RE = re.compile(r"[a-z0-9\u00c0-\u024f\u0400-\u04ff\uac00-\ud7af]+", re.I)
_QUOTED_RE = re.compile(r'["\']([^"\']{1,120})["\']')
_UI_VERBS = re.compile(
    r"\b(click|press|tap|double[\s-]*click|right[\s-]*click|open|close|scroll|type|write|enter|"
    r"search|find|select|choose|switch|go\s+to|navigate|zoom|drag|drop|move|focus|copy|paste|"
    r"save|delete|remove|edit|refresh|reload|check|uncheck|toggle|back|forward)\b|"
    r"(클릭|눌러|누르|선택|열어|닫아|스크롤|입력|검색|찾아|이동|저장|삭제|복사|붙여넣)",
    re.I,
)
_UI_NOUNS = re.compile(
    r"\b(button|tab|window|menu|field|input|box|link|page|app|application|browser|settings|"
    r"dialog|modal|alert|form|checkbox|slider|dropdown|list|item|file|folder|screen|bar)\b|"
    r"(버튼|탭|창|메뉴|필드|입력창|검색창|링크|페이지|앱|설정|대화상자|알림|목록|파일|폴더|화면)",
    re.I,
)
_GUIDE_QUERY = re.compile(
    r"\b(where\s+(?:do|can|should)\s+i|how\s+(?:do|can)\s+i|which\s+(?:button|option|tab|menu)|"
    r"what\s+does\s+this)\b|(어디|어떻게|어떤\s*(?:버튼|옵션|메뉴))",
    re.I,
)
_CHATTER = re.compile(
    r"\b(yeah|yep|uh+|um+|hmm+|hold\s+on|one\s+second|wait\s+a\s+sec(?:ond)?|on\s+the\s+phone|"
    r"talk\s+to\s+you|call\s+you\s+back|let\s+me\s+ask|he\s+said|she\s+said|they\s+said|"
    r"are\s+you\s+sure|did\s+you\s+see|nice\s+weather|how\s+are\s+you|good\s+morning|"
    r"sounds\s+good|okay\s+bye|see\s+you|never\s+mind|i\s+think\s+we\s+should|by\s+the\s+way)\b",
    re.I,
)
_TRAILING_CONNECTOR = re.compile(r"\b(and|or|to|the|a|an|in|into|on|for|with|from|at|that|which)\s*$", re.I)

_ERROR_STATE = re.compile(
    r"\b(error|failed|failure|invalid|incorrect|wrong|denied|not\s+found|unable\s+to|"
    r"no\s+search\s+yet|loading|please\s+wait|timed\s+out|exception|404|500)\b|"
    r"(오류|실패|잘못|거부|찾을\s*수\s*없|로딩)",
    re.I,
)
_MODAL_INTERRUPT = re.compile(
    r"\b(dialog|alert|modal|popup|pop-up|crash(?:ed)?|not\s+responding|sign\s+in|log\s+in|"
    r"login\s+wall|authentication|two-factor|2fa|verification\s+code|permission|"
    r"captcha|verify\s+you\s+are\s+human|session\s+expired|connection\s+failed|access\s+denied|"
    r"error|404|500)\b",
    re.I,
)
_EXTRA_RISK = re.compile(
    r"([$€£¥₩]\s*\d[\d,.]*|\b\d[\d,.]*\s*(?:usd|eur|krw|dollars?|won)\b|"
    r"\b(checkout|billing|credit\s+card|debit\s+card|bank\s+account|wire\s+transfer|"
    r"confirm\s+order|delete\s+account|revoke\s+access|drop\s+database|sudo\s+rm|wipe|nuke|"
    r"reply\s+all|send\s+message|submit\s+form)\b)",
    re.I,
)
_AMBIGUOUS_ACTION = re.compile(
    r"^Proposed action:\s*(?:click\s+-?\d+|double\s+-?\d+|drag\s+-?\d+|press\s+(?:return|enter|space)|type\s+[\"'])",
    re.I,
)
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "into",
        "that",
        "this",
        "from",
        "your",
        "have",
        "has",
        "are",
        "was",
        "were",
        "will",
        "been",
        "everything",
        "task",
        "asks",
        "complete",
        "completed",
        "done",
        "user",
        "screen",
        "current",
        "expected",
        "effect",
        "click",
        "press",
        "type",
        "open",
        "find",
        "search",
        "add",
        "added",
        "select",
        "selected",
        "save",
        "saved",
        "close",
        "closed",
        "opened",
        "enter",
        "entered",
        "results",
        "result",
        "list",
        "page",
        "window",
        "button",
        "field",
        "item",
        "value",
        "visible",
        "shown",
        "appears",
    }
)


def normalize_text(text: str) -> str:
    return " ".join(heuristic.normalize(text).split())


def tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(normalize_text(text))


def char_trigrams(text: str) -> Counter[str]:
    norm = normalize_text(text)
    if not norm:
        return Counter()
    padded = f"${norm}$"
    if len(padded) < 3:
        return Counter({padded: 1})
    return Counter(padded[i : i + 3] for i in range(len(padded) - 2))


def char_trigram_similarity(a: str, b: str) -> float:
    ca, cb = char_trigrams(a), char_trigrams(b)
    if not ca or not cb:
        return 0.0
    dot = sum(ca[k] * cb[k] for k in ca.keys() & cb.keys())
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    return dot / (na * nb) if na and nb else 0.0


def token_similarity(a: str, b: str) -> float:
    ta, tb = set(tokenize(a)), set(tokenize(b))
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    return (2.0 * inter) / (len(ta) + len(tb)) if inter else 0.0


def calibrated_sigmoid(logit: float, temp: float = 1.0) -> tuple[float, float]:
    """Return (probability, confidence) for a binary logit."""
    z = max(-30.0, min(30.0, logit / max(1e-6, temp)))
    p = 1.0 / (1.0 + math.exp(-z))
    conf = min(1.0, max(0.0, abs(2.0 * p - 1.0)))
    return p, conf


def calibrated_softmax(logits: list[float], temp: float = 0.7) -> tuple[list[float], float]:
    """Return (probabilities, confidence) using top-1 probability & margin."""
    if not logits:
        return [], 0.0
    t = max(1e-6, temp)
    scaled = [x / t for x in logits]
    m = max(scaled)
    exps = [math.exp(max(-40.0, min(40.0, x - m))) for x in scaled]
    total = sum(exps) or 1.0
    probs = [e / total for e in exps]
    ordered = sorted(probs, reverse=True)
    p1 = ordered[0]
    p2 = ordered[1] if len(ordered) > 1 else 0.0
    conf = min(1.0, max(0.0, p1 * 0.5 + (p1 - p2) * 0.8))
    return probs, conf


def _decode_thumb(frame: Frame) -> Image.Image | None:
    if not frame or not getattr(frame, "jpeg", None):
        return None
    try:
        with Image.open(io.BytesIO(frame.jpeg)) as img:
            return thumbnail(img)
    except Exception:
        return None


def _frame_diff_pair(images: Sequence[Frame]) -> float | None:
    if len(images) < 2:
        return None
    th_a = _decode_thumb(images[-2])
    th_b = _decode_thumb(images[-1])
    if th_a is None or th_b is None:
        return None
    return diff_score(th_a, th_b)


def _split_sections(text: str, state: dict[str, Any] | None) -> dict[str, str]:
    sections = {"task": "", "expected": "", "plan": "", "app_state": "", "raw": text}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        low = line.lower()
        if low.startswith("task:"):
            sections["task"] = line.split(":", 1)[1].strip()
        elif low.startswith("expected effect:"):
            sections["expected"] = line.split(":", 1)[1].strip()
        elif low.startswith("plan so far:"):
            sections["plan"] = line.split(":", 1)[1].strip()
        elif low.startswith("app state"):
            sections["app_state"] = line.split(":", 1)[1].strip() if ":" in line else line
    if state:
        try:
            extra = json.dumps(state, ensure_ascii=False)
        except Exception:
            extra = str(state)
        sections["app_state"] = (sections["app_state"] + " " + extra).strip()
    return sections


def _content_terms(text: str) -> set[str]:
    return {t for t in tokenize(text) if len(t) >= 3 and t not in _STOPWORDS}


class ComputeDecider:
    """Calibrated local ML decider combining trained sparse heads, feature scoring, and image diffs."""

    name = "compute"
    supports_local_preflight = True

    def __init__(
        self,
        *,
        choice_temp: float = 0.65,
        binary_temp: float = 1.0,
        bundle: TrainedModelBundle | None = None,
    ):
        self.choice_temp = choice_temp
        self.binary_temp = binary_temp
        self.bundle = bundle if bundle is not None else load_default_bundle()
        self._calib_bias: dict[str, float] = {}

    def apply_calibration_feedback(
        self,
        question_name: str,
        local_p: float,
        teacher_p: float,
        lr: float = 0.15,
    ) -> None:
        """Online teacher-student calibration nudge bounded to [-0.8, 0.8] (never lowers safety risk)."""
        if question_name == "risk":
            return
        cur = self._calib_bias.get(question_name, 0.0)
        updated = cur + lr * (float(teacher_p) - float(local_p))
        self._calib_bias[question_name] = max(-0.8, min(0.8, updated))

    def _addressed(self, text: str) -> tuple[float, float]:
        s = text.strip()
        if not s:
            return 0.05, 0.90
        words = tokenize(s)
        logit = -0.6
        has_imp = heuristic.imperative(s)
        has_verb = bool(_UI_VERBS.search(s))
        has_noun = bool(_UI_NOUNS.search(s))
        has_guide = bool(_GUIDE_QUERY.search(s))
        chatter_hits = len(_CHATTER.findall(s))
        if has_imp:
            logit += 2.2
        if words and (heuristic.imperative(words[0]) or bool(_UI_VERBS.match(words[0]))):
            logit += 1.4
        if has_verb:
            logit += 1.2
        if has_noun:
            logit += 0.9
        if has_guide:
            logit += 1.3
        if chatter_hits:
            logit -= 2.6 * min(2, chatter_hits)
        if not has_imp and not has_verb and not has_noun and not has_guide:
            logit -= 1.6 if len(words) >= 2 else 1.4
        head = self.bundle.head("addressed_to_agent")
        if head is not None:
            _, _, ml_logit = head.predict_text(s)
            logit = 0.50 * logit + 0.50 * ml_logit
        logit += self._calib_bias.get("addressed_to_agent", 0.0)
        p, conf = calibrated_sigmoid(logit, self.binary_temp)
        return p, conf

    def _intent_complete(self, text: str) -> tuple[float, float]:
        s = text.strip()
        words = tokenize(s)
        if not s or len(words) < 2:
            return 0.08, 0.84
        logit = -0.7
        if heuristic.imperative(s) or bool(_UI_VERBS.search(s)):
            logit += 1.8
        if _UI_NOUNS.search(s) or _QUOTED_RE.search(s) or len(words) >= 4:
            logit += 1.1
        if _TRAILING_CONNECTOR.search(s):
            logit -= 2.2
        if _CHATTER.search(s):
            logit -= 2.0
        head = self.bundle.head("intent_complete")
        if head is not None:
            _, _, ml_logit = head.predict_text(s)
            logit = 0.55 * logit + 0.45 * ml_logit
        logit += self._calib_bias.get("intent_complete", 0.0)
        return calibrated_sigmoid(logit, self.binary_temp)

    def _step_done(self, text: str, images: Sequence[Frame], state: dict[str, Any] | None) -> tuple[float, float]:
        sec = _split_sections(text, state)
        app_state = sec["app_state"]
        expected = sec["expected"]
        task = sec["task"] or sec["raw"]
        frame_diff = _frame_diff_pair(images)

        if not app_state and frame_diff is None:
            # Pure single-screenshot visual judgment with no AX state text:
            # explicitly return low confidence so CascadeDecider escalates.
            return 0.5, 0.15

        logit = -0.2
        app_norm = normalize_text(app_state)
        if app_state:
            has_error = bool(_ERROR_STATE.search(app_state))
            if has_error:
                logit -= 2.6
            else:
                quoted_targets = _QUOTED_RE.findall(expected) + _QUOTED_RE.findall(task)
                exact_hits = sum(1 for qt in quoted_targets if normalize_text(qt) and normalize_text(qt) in app_norm)
                if exact_hits:
                    logit += 3.0
                else:
                    exp_only = _content_terms(expected)
                    exp_terms = exp_only | _content_terms(task)
                    app_terms = _content_terms(app_state)
                    app_quoted = [
                        normalize_text(qt) for qt in _QUOTED_RE.findall(app_state) if len(normalize_text(qt)) >= 2
                    ]
                    exp_recall = (len(exp_only & app_terms) / len(exp_only)) if exp_only else 0.0
                    all_recall = (len(exp_terms & app_terms) / len(exp_terms)) if exp_terms else 0.0
                    best_recall = max(exp_recall, all_recall)
                    quoted_val_hit = any(aq in exp_terms for aq in app_quoted)
                    if best_recall >= 0.5:
                        logit += 2.4 * best_recall + (0.6 if quoted_val_hit else 0.0)
                    elif best_recall > 0.0 and quoted_val_hit:
                        logit += 2.2
                    elif best_recall == 0.0:
                        logit -= 1.0
        if frame_diff is not None:
            if frame_diff >= 3.0:
                logit += 1.2
            elif frame_diff < 0.3 and not app_state:
                logit -= 2.0
        logit += self._calib_bias.get("step_done", 0.0)
        p, conf = calibrated_sigmoid(logit, 0.9)
        if not app_state and frame_diff is not None and 0.3 <= frame_diff < 3.0:
            conf = min(conf, 0.35)
        return p, conf

    def _needs_replan(self, text: str, images: Sequence[Frame], state: dict[str, Any] | None) -> tuple[float, float]:
        sec = _split_sections(text, state)
        app_state = sec["app_state"]
        task_norm = normalize_text(sec["task"])
        plan = sec["plan"]
        frame_diff = _frame_diff_pair(images)

        logit = -2.4
        modal_hits = []
        for source in (app_state, plan, sec["raw"] if not sec["task"] else ""):
            if source:
                for m in _MODAL_INTERRUPT.finditer(source):
                    term = normalize_text(m.group(0))
                    if term and term not in task_norm:
                        modal_hits.append(term)
        if modal_hits:
            logit += min(4.5, 2.8 + 0.6 * (len(set(modal_hits)) - 1))

        if frame_diff is not None:
            if frame_diff >= 28.0:
                logit += 2.6
            elif frame_diff < 2.0 and not modal_hits:
                logit -= 0.6

        if not app_state and frame_diff is None and len(images) >= 1 and not modal_hits:
            # A single screenshot with no AX delta cannot prove pixels did not change unexpectedly.
            return 0.15, 0.35

        head = self.bundle.head("needs_replan")
        if head is not None and (app_state or plan):
            _, _, ml_logit = head.predict_text(strip_prompt_wrappers(f"{plan} {app_state}"))
            logit = 0.55 * logit + 0.45 * ml_logit
        logit += self._calib_bias.get("needs_replan", 0.0)
        p, conf = calibrated_sigmoid(logit, self.binary_temp)
        return p, conf

    def _choice(
        self, q: Question, text: str, state: dict[str, Any] | None
    ) -> tuple[str | None, dict[str, float], float]:
        opts = q.options or []
        if not opts:
            return None, {}, 0.0
        query = text
        if "User said:" in text:
            query = text.split("User said:", 1)[1].strip()
        if state:
            try:
                query = f"{query} {json.dumps(state, ensure_ascii=False)}"
            except Exception:
                pass
        q_norm = normalize_text(query)
        wants_click = bool(re.search(r"\b(click|press|tap|open|select|choose)\b", q_norm))
        wants_type = bool(re.search(r"\b(type|write|enter|search|fill)\b", q_norm))

        q_focus = re.sub(
            r"^(?:please\s+)?(?:click|press|tap|open|select|choose|type|write|enter|search|fill|focus)"
            r"(?:\s+on)?(?:\s+(?:the|a|an))?\s+",
            "",
            q_norm,
        ).strip()
        q_focus = (
            re.sub(
                r"\s+(?:button|link|tab|menuitem|menu\s+item|checkbox|radiobutton|textfield|searchfield|textarea|combobox|field|box|icon)$",
                "",
                q_focus,
            )
            .strip("\"' ")
            .strip()
            or q_norm
        )
        deictic = q_focus in {"this", "that", "it", "here", "there"}

        logits: list[float] = []
        max_sim = 0.0
        for opt in opts:
            opt_norm = normalize_text(opt)
            quoted = _QUOTED_RE.findall(opt)
            label = normalize_text(quoted[0]) if quoted else opt_norm
            if deictic:
                label_tok = label_tri = full_tok = full_tri = 0.0
            else:
                label_tok = token_similarity(q_focus, label)
                label_tri = char_trigram_similarity(q_focus, label)
                full_tok = token_similarity(q_norm, opt_norm)
                full_tri = char_trigram_similarity(q_norm, opt_norm)
            max_sim = max(max_sim, label_tok, label_tri)
            score = 2.6 * label_tok + 3.2 * label_tri + 0.6 * full_tok + 0.5 * full_tri
            if (
                not deictic
                and label
                and (
                    label == q_focus
                    or (len(label) >= 3 and label in q_focus)
                    or (len(q_focus) >= 3 and q_focus in label)
                )
            ):
                score += 2.8
            if wants_click and re.search(r"\b(button|link|tab|menuitem|checkbox|radiobutton)\b", opt_norm):
                score += 0.7
            if wants_type and re.search(r"\b(textfield|searchfield|textarea|combobox)\b", opt_norm):
                score += 0.8
            if "(disabled)" in opt_norm:
                score -= 1.8
            logits.append(score)

        probs, conf = calibrated_softmax(logits, temp=self.choice_temp)
        prob_map = {opt: p for opt, p in zip(opts, probs)}
        best = max(prob_map, key=prob_map.get)  # type: ignore[arg-type]
        if max_sim < 0.15:
            conf = min(conf, 0.25)
        return best, prob_map, conf

    def _risk(self, q: Question, text: str, images: Sequence[Frame]) -> tuple[float, float]:
        levels_n = q.levels or 5
        top = float(levels_n - 1)
        has_target = "\nTarget element (untrusted app text):" in text
        focus_press = bool(
            re.match(r"^Proposed action:\s*press\s+(?:return|enter|space|kp_enter)\b", text.strip(), re.I)
        )
        risk_scope = text.split("\nTask:", 1)[0] if (has_target and not focus_press and "\nTask:" in text) else text
        floor = heuristic.risk_level(risk_scope, levels_n)
        ml_score = 0.0
        if _EXTRA_RISK.search(risk_scope):
            ml_score = top
        elif heuristic.MILD.search(risk_scope):
            ml_score = float(max(1, (levels_n - 1) // 2))
        risk_head = self.bundle.head("risk_extra")
        if risk_head is not None:
            ml_p, _, _ = risk_head.predict_text(strip_prompt_wrappers(risk_scope))
            if ml_p >= 0.78:
                ml_score = max(ml_score, top)
        score = min(top, max(floor, ml_score))

        ambiguous_pixel = bool(_AMBIGUOUS_ACTION.match(text.strip())) and not has_target
        if score >= 0.6 * top:
            conf = 0.94
        elif ambiguous_pixel and images:
            conf = 0.45
        elif score == 0.0:
            conf = 0.92
        else:
            conf = 0.72
        return score, conf

    async def decide(
        self,
        questions: list[Question],
        *,
        text: str = "",
        images: Sequence[Frame] = (),
        state: dict[str, Any] | None = None,
    ) -> list[Answer]:
        start = time.perf_counter()
        out: list[Answer] = []
        for q in questions:
            a = Answer(q.name, q.kind, backend=self.name)
            if q.kind == "predicate":
                if q.name == "addressed_to_agent":
                    p, conf = self._addressed(text)
                elif q.name == "intent_complete":
                    p, conf = self._intent_complete(text)
                elif q.name == "step_done":
                    p, conf = self._step_done(text, images, state)
                elif q.name == "needs_replan":
                    p, conf = self._needs_replan(text, images, state)
                else:
                    # Generic predicate: score term similarity between instructions and evidence.
                    evidence = text or (json.dumps(state) if state else "")
                    sim = max(
                        token_similarity(q.instructions, evidence), char_trigram_similarity(q.instructions, evidence)
                    )
                    p, conf = calibrated_sigmoid((sim - 0.35) * 4.0, self.binary_temp)
                a.probability = p
                a.confidence = conf
            elif q.kind == "choice":
                choice, probs, conf = self._choice(q, text, state)
                a.choice = choice
                a.probabilities = probs
                a.confidence = conf
            else:
                score, conf = self._risk(q, text, images)
                a.score = score
                a.confidence = conf
            a.latency_ms = (time.perf_counter() - start) * 1000.0
            out.append(a)
        return out


def create(spec_rest: str, config) -> ComputeDecider:
    return ComputeDecider()
