"""Safe numeric bandit persistence and session-only parametric action compiler.

Security boundaries:
- `BanditStore` stores ONLY numeric weights (`a_inv`, `b`, `updates`, `dim`,
  `alpha`, `reg`) on disk under `data_dir` with owner-only permissions (0600 on
  POSIX). It never writes prompts, typed strings, app names, or PII to disk.
- `ParametricActionCache` lives strictly in memory per Session / Brain and
  never serializes compiled templates or request patterns to disk.
- Every cached `type` step enforces `SafetyGate.fast_field` + `risky` +
  `SENSITIVE_FIELD` checks, and slot values must come verbatim from the user's
  request (never from arbitrary model-invented literals).
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .ax_compute import ContextualActionBandit
from .commands import Command, command_element, element_dialog, element_name, parse_line, quote
from .decide.local import readings, risky
from .elements import ACTIONABLE, ElementTable
from .redact import redact
from .safety.gate import SENSITIVE_FIELD, SafetyGate

BANDIT_FILE = "compute-bandit.json"
MAX_CACHE_ENTRIES = 64
MAX_STEPS = 4
MAX_REQUEST_LEN = 240
MAX_SLOT_LEN = 80


def _normalize_app(name: str) -> str:
    s = str(name or "").strip().lower()
    for suffix in (".app", ".exe"):
        s = s.removesuffix(suffix)
    return s.strip()


class BanditStore:
    """Atomic, numeric-only disk persistence for `ContextualActionBandit`."""

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()

    @classmethod
    def in_data_dir(cls, data_dir: str | Path) -> BanditStore:
        return cls(Path(data_dir).expanduser() / BANDIT_FILE)

    def load(self) -> ContextualActionBandit:
        if not self.path.is_file():
            return ContextualActionBandit()
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return ContextualActionBandit()
        if not isinstance(data, dict) or data.get("version") != 1:
            return ContextualActionBandit()
        try:
            dim = int(data["dim"])
            alpha = float(data["alpha"])
            reg = float(data["reg"])
            updates = int(data["updates"])
            a_inv = [[float(v) for v in row] for row in data["a_inv"]]
            b = [float(v) for v in data["b"]]
        except (KeyError, TypeError, ValueError):
            return ContextualActionBandit()

        if dim != 7 or alpha <= 0.0 or reg <= 0.0 or updates < 0:
            return ContextualActionBandit()
        if not (math.isfinite(alpha) and math.isfinite(reg)):
            return ContextualActionBandit()
        if len(a_inv) != dim or len(b) != dim:
            return ContextualActionBandit()
        if any(len(row) != dim for row in a_inv):
            return ContextualActionBandit()
        if any(not math.isfinite(v) for row in a_inv for v in row):
            return ContextualActionBandit()
        if any(not math.isfinite(v) for v in b):
            return ContextualActionBandit()
        if any(a_inv[i][i] <= 0.0 for i in range(dim)):
            return ContextualActionBandit()

        bandit = ContextualActionBandit(dim=dim, alpha=alpha, reg=reg)
        bandit.a_inv = a_inv
        bandit.b = b
        bandit.updates = updates
        return bandit

    def save(self, bandit: ContextualActionBandit) -> None:
        payload = {
            "version": 1,
            "dim": int(bandit.dim),
            "alpha": round(float(bandit.alpha), 8),
            "reg": round(float(bandit.reg), 8),
            "updates": int(bandit.updates),
            "a_inv": [[round(float(v), 10) for v in row] for row in bandit.a_inv],
            "b": [round(float(v), 10) for v in bandit.b],
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
        parent = self.path.parent
        parent.mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            try:
                os.chmod(parent, 0o700)
            except OSError:
                pass
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=parent,
                prefix=".compute-bandit-",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_path = Path(fh.name)
                fh.write(encoded)
            if os.name != "nt":
                try:
                    os.chmod(tmp_path, 0o600)
                except OSError:
                    pass
            os.replace(tmp_path, self.path)
            tmp_path = None
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass


@dataclass(frozen=True)
class CompiledStep:
    action: str  # press | focus | type
    role: str
    label: str
    slot_index: int | None = None


@dataclass(frozen=True)
class CompiledTemplate:
    cache_key: str
    app_key: str
    skeleton: str
    pattern: re.Pattern[str]
    steps: tuple[CompiledStep, ...]
    n_slots: int


class ParametricActionCache:
    """Session-only parametric UI macro compiler learned from verified LLM planner turns."""

    def __init__(self, *, max_entries: int = MAX_CACHE_ENTRIES):
        self.max_entries = max(1, int(max_entries))
        self._entries: OrderedDict[str, CompiledTemplate] = OrderedDict()
        self.stats: dict[str, int] = {"compiled": 0, "hits": 0, "misses": 0, "invalidated": 0}

    def __len__(self) -> int:
        return len(self._entries)

    @staticmethod
    def _clean_slot(val: str) -> str | None:
        if not isinstance(val, str):
            return None
        s = val.strip()
        if not s or len(s) > MAX_SLOT_LEN or not s.isprintable() or "\n" in s or "\r" in s:
            return None
        if redact(s) != s or risky(s):
            return None
        if any(SENSITIVE_FIELD.search(r) for r in readings(s)):
            return None
        if re.search(r"\b(?:and\s+then|then)\b|[;|]", s, re.I):
            return None
        return s

    @staticmethod
    def _find_slot_span(request: str, literal: str, occupied: list[tuple[int, int]]) -> tuple[int, int] | None:
        if not literal or len(literal) > MAX_SLOT_LEN:
            return None
        for quote_char in ('"', "'", ""):
            needle = f"{quote_char}{literal}{quote_char}" if quote_char else literal
            for m in re.finditer(re.escape(needle), request, flags=re.I):
                a, b = m.span()
                if any(not (b <= oa or a >= ob) for oa, ob in occupied):
                    continue
                if quote_char == "":
                    before_alnum = a > 0 and request[a - 1].isalnum()
                    after_alnum = b < len(request) and request[b].isalnum()
                    if before_alnum or after_alnum:
                        continue
                return a, b
        return None

    def compile_from_turn(
        self,
        app: str,
        request: str,
        commands: Sequence[Command],
    ) -> CompiledTemplate | None:
        if not isinstance(request, str):
            return None
        req = " ".join(request.strip().split())
        if not req or len(req) > MAX_REQUEST_LEN or not req.isprintable() or redact(req) != req:
            return None
        if any(SENSITIVE_FIELD.search(r) for r in readings(req)):
            return None
        if not (1 <= len(commands) <= MAX_STEPS):
            return None

        occupied: list[tuple[int, int]] = []
        slot_spans: list[tuple[int, int, int]] = []  # (start, end, slot_idx)
        steps: list[CompiledStep] = []

        for cmd in commands:
            if cmd.verb not in ("el_press", "el_focus", "el_type"):
                return None
            el = command_element(cmd)
            if not el or el.get("role") not in ACTIONABLE or element_dialog(el):
                return None
            label = element_name(el)
            if not label or not label.isprintable():
                return None
            action = cmd.verb.removeprefix("el_")
            slot_idx: int | None = None
            if cmd.verb == "el_type":
                if not SafetyGate.fast_field(el):
                    return None
                typed = cmd.args.get("text", "")
                if self._clean_slot(typed) is None:
                    return None
                span = self._find_slot_span(req, typed, occupied)
                if span is None:
                    return None
                slot_idx = len(slot_spans)
                occupied.append(span)
                slot_spans.append((span[0], span[1], slot_idx))
            steps.append(CompiledStep(action=action, role=el["role"], label=label, slot_index=slot_idx))

        # Build regex from request replacing spans with named non-greedy capture groups.
        slot_spans_sorted = sorted(slot_spans, key=lambda x: x[0])
        regex_parts: list[str] = ["^"]
        skel_parts: list[str] = []
        cursor = 0
        for a, b, s_idx in slot_spans_sorted:
            prefix_lit = req[cursor:a]
            regex_parts.append(re.escape(prefix_lit))
            regex_parts.append(f"[\"']?(?P<slot{s_idx}>[^\"'\\n\\r]+?)[\"']?")
            skel_parts.append(prefix_lit.lower())
            skel_parts.append(f"{{slot{s_idx}}}")
            cursor = b
        tail_lit = req[cursor:]
        regex_parts.append(re.escape(tail_lit))
        regex_parts.append(r"[.!\s]*$")
        skel_parts.append(tail_lit.lower())

        try:
            pattern = re.compile("".join(regex_parts), re.I)
        except re.error:
            return None

        app_norm = _normalize_app(app)
        skeleton = "".join(skel_parts).strip()
        cache_key = f"{app_norm}|{skeleton}"
        tpl = CompiledTemplate(
            cache_key=cache_key,
            app_key=app_norm,
            skeleton=skeleton,
            pattern=pattern,
            steps=tuple(steps),
            n_slots=len(slot_spans),
        )
        if cache_key in self._entries:
            self._entries.move_to_end(cache_key)
        else:
            self.stats["compiled"] += 1
        self._entries[cache_key] = tpl
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
        return tpl

    def resolve(
        self,
        app: str,
        request: str,
        table: ElementTable | None,
    ) -> tuple[str, tuple[Command, ...]] | None:
        if table is None or table.truncated or not table.elements:
            self.stats["misses"] += 1
            return None
        if not isinstance(request, str):
            self.stats["misses"] += 1
            return None
        req = " ".join(request.strip().split())
        if not req or len(req) > MAX_REQUEST_LEN or not req.isprintable() or redact(req) != req:
            self.stats["misses"] += 1
            return None
        if any(SENSITIVE_FIELD.search(r) for r in readings(req)):
            self.stats["misses"] += 1
            return None

        app_norm = _normalize_app(app)
        candidates = [tpl for tpl in reversed(list(self._entries.values())) if tpl.app_key in (app_norm, "")]
        for tpl in candidates:
            m = tpl.pattern.match(req)
            if m is None:
                continue
            slots: dict[int, str] = {}
            ok_slots = True
            for i in range(tpl.n_slots):
                val = self._clean_slot(m.group(f"slot{i}"))
                if val is None:
                    ok_slots = False
                    break
                slots[i] = val
            if not ok_slots:
                continue

            cmds: list[Command] = []
            ok_steps = True
            for idx, step in enumerate(tpl.steps, 1):
                matches = [
                    (n, el)
                    for n, el in table.elements.items()
                    if el.get("role") == step.role
                    and element_name(el) == step.label
                    and el.get("enabled") is not False
                    and not element_dialog(el)
                ]
                if len(matches) != 1:
                    ok_steps = False
                    break
                n, el = matches[0]
                if step.action == "type":
                    if not SafetyGate.fast_field(el) or step.slot_index not in slots:
                        ok_steps = False
                        break
                    line = f"type #{n} {quote(slots[step.slot_index])}"
                else:
                    line = f"{step.action} #{n}"
                parsed = parse_line(line, width=table.width, height=table.height, index=idx, elements=table)
                if not isinstance(parsed, Command):
                    ok_steps = False
                    break
                cmds.append(parsed)
            if ok_steps and cmds:
                self._entries.move_to_end(tpl.cache_key)
                self.stats["hits"] += 1
                return tpl.cache_key, tuple(cmds)

        self.stats["misses"] += 1
        return None

    def invalidate(self, cache_key: str) -> None:
        if cache_key in self._entries:
            del self._entries[cache_key]
            self.stats["invalidated"] += 1
