"""Tier-1 local compute AX action resolver and online LinUCB contextual bandit.

Resolves unambiguous single-step UI intents (`press`, `focus`, `search`,
`type_into`) directly against a live `ElementTable` in < 1 ms without calling
any LLM planner.

Safety and deferral guarantees:
- Multi-step or conditional phrases (`and then`, `until`, `if`, `;`, newlines)
  return None immediately so the LLM planner handles them.
- Truncated or missing element tables return None.
- Disabled elements and elements inside dialogs/sheets/alerts are excluded;
  typing/search additionally requires `SafetyGate.fast_field(el)`.
- Only resolves when calibrated confidence >= `min_confidence` AND probability
  margin over the runner-up >= `min_margin` AND semantic target match passes
  `min_similarity`.
- Emitted `Command` objects still flow through `Brain._dispatch` and
  `SafetyGate` verbatim, preserving every security floor and confirmation prompt.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Sequence

from .commands import Command, element_dialog, element_name, parse_line, quote
from .decide.compute import calibrated_softmax, char_trigram_similarity, normalize_text, token_similarity
from .elements import ACTIONABLE, ElementTable
from .safety.gate import SafetyGate

_MULTI_STEP = re.compile(
    r"\b(and\s+then|then|until|after|before|if|while|when|unless)\b|[;\n\r]",
    re.I,
)
_MULTI_STEP_KO = re.compile(
    r"(?:입력|적어|넣어|클릭|눌러|누르|선택|포커스|열어|검색|저장|삭제)(?:하고(?:\s*나서)?|\s*한\s*뒤|\s*후에?)\s+"
)
_CHAIN_UNSAFE = re.compile(
    r"\b(until|after|before|if|while|when|unless|check|verify|wait|inspect)\b|[;\n\r]",
    re.I,
)
_CHAIN_EN = re.compile(
    r"^(?P<first>.+?)\s*(?:,\s*)?(?:and\s+then|then|and)\s+(?P<second>(?:click|press|tap|select|choose|hit)\s+.+)$",
    re.I,
)
_CHAIN_KO = re.compile(
    r"^(?P<first>.+?(?:입력|선택|포커스))(?:하고(?:\s*나서)?|\s*후에?|\s*한\s*뒤)\s+(?P<second>.+?(?:클릭|눌러|누르|선택)(?:줘|주세요|해\s*줘|해줘|해)?)$"
)
_POLITE_PREFIX = re.compile(
    r"^(?:please\s+|hey\s+freefall[,\s]+|freefall[,\s]+|can\s+you\s+|could\s+you\s+|would\s+you\s+)+",
    re.I,
)
_POLITE_SUFFIX = re.compile(r"\s+please[.!]*$", re.I)

_SEARCH_INTENT = re.compile(
    r"^(?:search(?:\s+for)?|look\s+up)\s+(.+)$",
    re.I,
)
_SEARCH_KO = re.compile(r"^(.+?)\s*(?:을|를)?\s*검색(?:해\s*줘|해줘|해|하세요)?$")
_TYPE_INTO = re.compile(
    r"^(?:type|enter|write|fill|put)\s+(.+?)\s+(?:in|into|inside)\s+(?:the\s+)?(.+?)(?:\s+(?:field|box|input))?$",
    re.I,
)
_TYPE_INTO_KO = re.compile(
    r"^(?:the\s+)?(.+?)(?:\s*(?:필드|입력창|검색창|창))?(?:에|에서)\s+(.+?)\s*(?:을|를)?\s*(?:입력|적어|넣어)(?:줘|주세요|해\s*줘|해줘|해)?$"
)
_FOCUS_INTENT = re.compile(
    r"^(?:focus(?:\s+on)?|select\s+field)\s+(?:the\s+)?(.+?)$",
    re.I,
)
_PRESS_INTENT = re.compile(
    r"^(?:click|press|tap|open|select|choose|hit)\s+(?:on\s+)?(?:the\s+)?(.+?)$",
    re.I,
)
_PRESS_KO = re.compile(r"^(.+?)\s*(?:을|를)?\s*(?:클릭|눌러|누르|선택|열어)(?:줘|주세요|해\s*줘|해줘|해)?$")
_TARGET_SUFFIX = re.compile(r"\s+(?:button|link|tab|menu\s*item|checkbox|icon|field|box)$", re.I)

# Default 7D prior over:
# [exact_match, token_f1, char_trigram, verb_role_affinity, open_layer, pointer_proximity, duplicate_penalty]
DEFAULT_PRIOR = (0.30, 0.20, 0.18, 0.16, 0.06, 0.05, -0.28)

_PRESS_ROLES = frozenset(
    {
        "AXButton",
        "AXLink",
        "AXTab",
        "AXMenuItem",
        "AXMenuButton",
        "AXPopUpButton",
        "AXCheckBox",
        "AXRadioButton",
        "AXDisclosureTriangle",
        "AXRow",
        "AXCell",
    }
)
_TYPE_ROLES = frozenset({"AXSearchField", "AXTextField", "AXTextArea", "AXComboBox"})


@dataclass(frozen=True)
class ParsedIntent:
    kind: str  # press | focus | search | type_into
    target_query: str = ""
    text_value: str = ""


@dataclass(frozen=True)
class ResolvedPlan:
    commands: tuple[Command, ...]
    confidence: float
    margin: float
    element_id: int
    features: tuple[float, ...]
    intent: ParsedIntent


def _strip_quotes(text: str) -> str:
    s = text.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
        return s[1:-1].strip()
    return s


def _clean_target_phrase(phrase: str) -> str:
    s = _strip_quotes(phrase.strip().rstrip(".!"))
    s = re.sub(r"^(?:the|a|an)\s+", "", s, flags=re.I)
    stripped = _TARGET_SUFFIX.sub("", s).strip()
    return stripped or s


def parse_intent(request: str) -> ParsedIntent | None:
    if not isinstance(request, str):
        return None
    raw = request.strip()
    if not raw or len(raw) > 240 or _MULTI_STEP.search(raw) or _MULTI_STEP_KO.search(raw):
        return None
    # Defer "Click X and Y" unless "and" is inside quotes.
    unquoted = re.sub(r'["\'][^"\']*["\']', "", raw)
    if re.search(r"\band\b", unquoted, re.I):
        return None

    s = _POLITE_PREFIX.sub("", raw)
    s = _POLITE_SUFFIX.sub("", s).strip().rstrip(".!").strip()
    if not s:
        return None

    if m := _TYPE_INTO.match(s):
        val = _strip_quotes(m.group(1))
        tgt = _clean_target_phrase(m.group(2))
        if val and tgt:
            return ParsedIntent("type_into", target_query=tgt, text_value=val)

    if m := _TYPE_INTO_KO.match(s):
        tgt = _clean_target_phrase(m.group(1))
        val = _strip_quotes(m.group(2))
        if val and tgt:
            return ParsedIntent("type_into", target_query=tgt, text_value=val)

    if m := _SEARCH_INTENT.match(s):
        q = _strip_quotes(m.group(1))
        if q and not re.search(r"\b(in|into|on)\b", q, re.I):
            return ParsedIntent("search", target_query="search", text_value=q)

    if m := _SEARCH_KO.match(s):
        q = _strip_quotes(m.group(1))
        if q:
            return ParsedIntent("search", target_query="search", text_value=q)

    if m := _FOCUS_INTENT.match(s):
        tgt = _clean_target_phrase(m.group(1))
        if tgt:
            return ParsedIntent("focus", target_query=tgt)

    if m := _PRESS_INTENT.match(s):
        tgt = _clean_target_phrase(m.group(1))
        # Bare "click" / "click here" belongs to instant.py / pointer grounding.
        if tgt and normalize_text(tgt) not in {"here", "there", "it", "that", "this"}:
            return ParsedIntent("press", target_query=tgt)

    if m := _PRESS_KO.match(s):
        tgt = _clean_target_phrase(m.group(1))
        if tgt:
            return ParsedIntent("press", target_query=tgt)

    return None


def parse_chained_intent(request: str) -> tuple[ParsedIntent, ParsedIntent] | None:
    """Parse unambiguous single-screen 2-step compositions (type/focus + click/press)."""
    if not isinstance(request, str):
        return None
    raw = request.strip()
    if not raw or len(raw) > 240:
        return None
    unquoted = re.sub(r'["\'][^"\']*["\']', "", raw)
    if _CHAIN_UNSAFE.search(unquoted):
        return None

    s = _POLITE_PREFIX.sub("", raw)
    s = _POLITE_SUFFIX.sub("", s).strip().rstrip(".!").strip()
    m = _CHAIN_EN.match(s) or _CHAIN_KO.match(s)
    if not m:
        return None
    p1 = parse_intent(m.group("first").strip())
    p2 = parse_intent(m.group("second").strip())
    if p1 is None or p2 is None:
        return None
    if p1.kind not in ("type_into", "focus", "press") or p2.kind != "press":
        return None
    return (p1, p2)


class ContextualActionBandit:
    """7-feature Bayesian linear / LinUCB contextual bandit with Sherman-Morrison updates."""

    def __init__(
        self,
        *,
        dim: int = 7,
        alpha: float = 0.25,
        reg: float = 1.0,
        prior_w: Sequence[float] = DEFAULT_PRIOR,
    ):
        if len(prior_w) != dim:
            raise ValueError(f"prior_w length {len(prior_w)} != dim {dim}")
        self.dim = dim
        self.alpha = alpha
        self.reg = float(reg)
        self.updates = 0
        # A^{-1} starts as (1 / reg) * I, b starts as reg * prior_w so theta_0 == prior_w.
        self.a_inv: list[list[float]] = [[1.0 / self.reg if i == j else 0.0 for j in range(dim)] for i in range(dim)]
        self.b: list[float] = [self.reg * float(w) for w in prior_w]

    def weights(self) -> tuple[float, ...]:
        return tuple(sum(self.a_inv[i][j] * self.b[j] for j in range(self.dim)) for i in range(self.dim))

    def predict(self, x: Sequence[float]) -> tuple[float, float]:
        """Return (expected_reward, uncertainty_sigma) for feature vector `x`."""
        theta = self.weights()
        mean = sum(t * xi for t, xi in zip(theta, x))
        ax = [sum(self.a_inv[i][j] * x[j] for j in range(self.dim)) for i in range(self.dim)]
        quad = max(0.0, sum(xi * axi for xi, axi in zip(x, ax)))
        return mean, math.sqrt(quad)

    def ucb(self, x: Sequence[float]) -> float:
        mean, sigma = self.predict(x)
        return mean + self.alpha * sigma

    def update(self, x: Sequence[float], reward: float) -> None:
        ax = [sum(self.a_inv[i][j] * x[j] for j in range(self.dim)) for i in range(self.dim)]
        denom = 1.0 + sum(xi * axi for xi, axi in zip(x, ax))
        if denom <= 1e-12:
            return
        for i in range(self.dim):
            for j in range(self.dim):
                self.a_inv[i][j] -= (ax[i] * ax[j]) / denom
        for i in range(self.dim):
            self.b[i] += float(reward) * x[i]
        self.updates += 1


class AXActionResolver:
    """Resolve single-step UI intents over an `ElementTable` using compute + LinUCB."""

    def __init__(
        self,
        *,
        bandit: ContextualActionBandit | None = None,
        min_confidence: float = 0.84,
        min_margin: float = 0.25,
        min_similarity: float = 0.55,
        temp: float = 0.065,
    ):
        self.bandit = bandit or ContextualActionBandit()
        self.min_confidence = min_confidence
        self.min_margin = min_margin
        self.min_similarity = min_similarity
        self.temp = temp

    def _eligible(self, intent: ParsedIntent, el: dict) -> bool:
        role = el.get("role", "")
        if role not in ACTIONABLE or element_dialog(el):
            return False
        if intent.kind != "focus" and el.get("enabled") is False:
            return False
        if intent.kind in ("search", "type_into"):
            return role in _TYPE_ROLES and SafetyGate.fast_field(el)
        return True

    def _features(
        self,
        intent: ParsedIntent,
        el: dict,
        *,
        duplicate_count: int,
        pointer: tuple[int, int] | None,
        frame_size: tuple[int, int],
    ) -> tuple[tuple[float, ...], float]:
        label = element_name(el)
        q_norm = normalize_text(intent.target_query)
        l_norm = normalize_text(label)
        role = el.get("role", "")

        if intent.kind == "search":
            exact = 1.0 if (role == "AXSearchField" or "search" in l_norm) else 0.0
            tok = 1.0 if "search" in l_norm else token_similarity("search", label)
            tri = char_trigram_similarity("search", label) if label else (0.7 if role == "AXSearchField" else 0.0)
        else:
            exact = 1.0 if (q_norm and l_norm and q_norm == l_norm) else 0.0
            if not exact and q_norm and l_norm and (q_norm in l_norm or l_norm in q_norm):
                exact = 0.75
            tok = token_similarity(intent.target_query, label)
            tri = char_trigram_similarity(intent.target_query, label)

        if intent.kind == "press":
            role_aff = 1.0 if role in _PRESS_ROLES else -0.5
        elif intent.kind in ("search", "type_into"):
            role_aff = 1.0 if (role == "AXSearchField" and intent.kind == "search") or role in _TYPE_ROLES else -1.0
        else:
            role_aff = 0.5 if role in ACTIONABLE else 0.0

        open_layer = 1.0 if el.get("layer") else 0.0
        prox = 0.0
        if pointer is not None:
            cx = el["x"] + el["w"] / 2.0
            cy = el["y"] + el["h"] / 2.0
            diag = math.hypot(max(1, frame_size[0]), max(1, frame_size[1]))
            prox = max(0.0, 1.0 - math.hypot(cx - pointer[0], cy - pointer[1]) / diag)
        dup_pen = min(1.0, max(0, duplicate_count - 1) / 2.0)

        sim_floor = max(exact, tok, tri)
        return (exact, tok, tri, role_aff, open_layer, prox, dup_pen), sim_floor

    def _find_search_button(self, table: ElementTable) -> int | None:
        matches = [
            n
            for n, el in table.elements.items()
            if el.get("role") in {"AXButton", "AXMenuButton"}
            and el.get("enabled") is not False
            and not element_dialog(el)
            and normalize_text(element_name(el)) in {"search", "go", "find", "검색"}
        ]
        return matches[0] if len(matches) == 1 else None

    def _resolve_single(
        self,
        intent: ParsedIntent,
        table: ElementTable,
        *,
        pointer: tuple[int, int] | None,
        frame_size: tuple[int, int],
    ) -> tuple[list[str], float, float, int, tuple[float, ...]] | None:
        candidates = [(n, el) for n, el in table.elements.items() if self._eligible(intent, el)]
        if not candidates:
            return None

        label_counts: dict[str, int] = {}
        for _, el in candidates:
            key = f"{el.get('role', '')}:{normalize_text(element_name(el))}"
            label_counts[key] = label_counts.get(key, 0) + 1

        scored: list[tuple[int, dict, tuple[float, ...], float, float]] = []
        for n, el in candidates:
            key = f"{el.get('role', '')}:{normalize_text(element_name(el))}"
            feats, sim_floor = self._features(
                intent,
                el,
                duplicate_count=label_counts[key],
                pointer=pointer,
                frame_size=frame_size,
            )
            mean, _ = self.bandit.predict(feats)
            scored.append((n, el, feats, mean, sim_floor))

        probs, conf = calibrated_softmax([row[3] for row in scored], temp=self.temp)
        order = sorted(range(len(scored)), key=lambda i: probs[i], reverse=True)
        best_i = order[0]
        p1 = probs[best_i]
        p2 = probs[order[1]] if len(order) > 1 else 0.0
        margin = p1 - p2

        best_n, best_el, best_feats, _, best_sim = scored[best_i]
        if intent.kind == "search":
            unique_search_role = (
                best_el.get("role") == "AXSearchField"
                and sum(1 for _, e in candidates if e.get("role") == "AXSearchField") == 1
            )
            if not unique_search_role and best_sim < self.min_similarity:
                return None
        elif best_sim < self.min_similarity:
            return None

        best_key = f"{best_el.get('role', '')}:{normalize_text(element_name(best_el))}"
        if label_counts[best_key] > 1 and not best_el.get("layer"):
            return None

        if conf < self.min_confidence or margin < self.min_margin:
            return None

        lines: list[str]
        if intent.kind == "press":
            lines = [f"press #{best_n}"]
        elif intent.kind == "focus":
            lines = [f"focus #{best_n}"]
        elif intent.kind == "type_into":
            lines = [f"type #{best_n} {quote(intent.text_value)}"]
        else:
            btn_n = self._find_search_button(table)
            lines = [f"type #{best_n} {quote(intent.text_value)}"]
            lines.append(f"press #{btn_n}" if btn_n is not None else "press return")
        return lines, conf, margin, best_n, best_feats

    def resolve(
        self,
        request: str,
        table: ElementTable | None,
        *,
        pointer: tuple[int, int] | None = None,
        frame_size: tuple[int, int] | None = None,
    ) -> ResolvedPlan | None:
        if table is None or table.truncated or not table.elements:
            return None
        size = frame_size or (table.width, table.height)
        intent = parse_intent(request)
        if intent is not None:
            single = self._resolve_single(intent, table, pointer=pointer, frame_size=size)
            if single is None:
                return None
            lines, conf, margin, best_n, best_feats = single
            primary_intent = intent
        else:
            chained = parse_chained_intent(request)
            if chained is None:
                return None
            r1 = self._resolve_single(chained[0], table, pointer=pointer, frame_size=size)
            r2 = self._resolve_single(chained[1], table, pointer=pointer, frame_size=size)
            if r1 is None or r2 is None:
                return None
            lines = [*r1[0], *r2[0]]
            conf = min(r1[1], r2[1])
            margin = min(r1[2], r2[2])
            best_n = r1[3]
            best_feats = r1[4]
            primary_intent = chained[0]

        cmds: list[Command] = []
        for idx, line in enumerate(lines, 1):
            parsed = parse_line(line, width=table.width, height=table.height, index=idx, elements=table)
            if not isinstance(parsed, Command):
                return None
            cmds.append(parsed)

        return ResolvedPlan(
            commands=tuple(cmds),
            confidence=conf,
            margin=margin,
            element_id=best_n,
            features=best_feats,
            intent=primary_intent,
        )

    def observe_planner_action(
        self,
        request: str,
        table: ElementTable | None,
        cmd: Command,
        *,
        pointer: tuple[int, int] | None = None,
        frame_size: tuple[int, int] | None = None,
    ) -> bool:
        """Teacher-student distillation: update LinUCB bandit from a verified planner AX command."""
        if table is None or table.truncated or not table.elements:
            return False
        if cmd.verb not in ("el_press", "el_focus", "el_type"):
            return False
        target_n = cmd.args.get("el")
        if target_n not in table.elements:
            return False
        target_el = table.elements[target_n]
        if element_dialog(target_el) or (cmd.verb != "el_focus" and target_el.get("enabled") is False):
            return False
        if cmd.verb == "el_type" and not SafetyGate.fast_field(target_el):
            return False

        intent = parse_intent(request)
        if intent is None:
            kind = "press" if cmd.verb == "el_press" else ("focus" if cmd.verb == "el_focus" else "type_into")
            intent = ParsedIntent(kind=kind, target_query=str(request or "")[:160])

        candidates = [(n, el) for n, el in table.elements.items() if self._eligible(intent, el)]
        if not any(n == target_n for n, _ in candidates):
            return False

        label_counts: dict[str, int] = {}
        for _, el in candidates:
            key = f"{el.get('role', '')}:{normalize_text(element_name(el))}"
            label_counts[key] = label_counts.get(key, 0) + 1

        size = frame_size or (table.width, table.height)
        pos_feats: tuple[float, ...] | None = None
        negatives: list[tuple[float, tuple[float, ...]]] = []
        for n, el in candidates:
            key = f"{el.get('role', '')}:{normalize_text(element_name(el))}"
            feats, _ = self._features(
                intent,
                el,
                duplicate_count=label_counts[key],
                pointer=pointer,
                frame_size=size,
            )
            if n == target_n:
                pos_feats = feats
            else:
                mean, _ = self.bandit.predict(feats)
                negatives.append((mean, feats))

        if pos_feats is None:
            return False
        self.bandit.update(pos_feats, 1.0)
        # Mild negative feedback on top-2 highest-scoring unchosen candidates so the bandit separates future pairs.
        negatives.sort(key=lambda pair: pair[0], reverse=True)
        for _, neg_feats in negatives[:2]:
            self.bandit.update(neg_feats, 0.0)
        return True
