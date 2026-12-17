"""Trained & temperature-calibrated sparse linear ML models for local decisions.

Uses deterministic signed Blake2b feature hashing over word unigrams, word
bigrams, multilingual character 2/3-grams, and structural meta-tokens.
Inference is pure stdlib Python in ~0.05-0.25 ms with zero network or GPU cost.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

DEFAULT_DIM = 2048

_WORD_RE = re.compile(
    r"[a-z0-9\u00c0-\u024f\u0400-\u04ff\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]+",
    re.I,
)
_QUOTED_RE = re.compile(r'["\']([^"\']{1,120})["\']')
_DIGIT_RE = re.compile(r"\d")
_TRAILING_CONN_RE = re.compile(
    r"(?:\b(?:and|or|to|the|a|an|in|into|on|for|with|from|at|that|which|my|your)|"
    r"(?:그리고|하고|에서|으로|를|을|에|의))\s*(?:\.{2,}|…)?\s*$",
    re.I,
)
_WRAPPER_RE = re.compile(
    r"(?:Proposed action:|Target element \(untrusted app text\):|Plan so far:|App state(?:\s+from accessibility)?(?:\s*\(untrusted app text\))?:|Task:|Expected effect:)",
    re.I,
)


def normalize_ml(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(text or "")).lower().split())


def tokenize_ml(text: str) -> list[str]:
    return _WORD_RE.findall(normalize_ml(text))


def strip_prompt_wrappers(text: str) -> str:
    """Strip repetitive Freefall prompt scaffolding and ephemeral element IDs."""
    cleaned = _WRAPPER_RE.sub(" ", str(text or ""))
    cleaned = re.sub(r"#\d+\b", " ", cleaned)
    return " ".join(cleaned.split())


def hash_bucket(token: str, dim: int = DEFAULT_DIM) -> tuple[int, float]:
    """Deterministic signed feature hashing via blake2b."""
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little")
    idx = val % dim
    sign = 1.0 if (val >> 63) == 0 else -1.0
    return idx, sign


def extract_text_features(
    text: str,
    *,
    dim: int = DEFAULT_DIM,
    prefix: str = "",
) -> dict[int, float]:
    """Extract L2-normalized sparse hashed features from text."""
    norm = normalize_ml(text)
    if not norm:
        return {}

    counts: dict[int, float] = {}

    def add(feat: str, weight: float = 1.0) -> None:
        key = f"{prefix}{feat}" if prefix else feat
        idx, sign = hash_bucket(key, dim)
        counts[idx] = counts.get(idx, 0.0) + sign * weight

    words = _WORD_RE.findall(norm)
    for i, w in enumerate(words):
        add(f"w:{w}", 2.0)
        if i == 0:
            add(f"start:{w}", 0.9)
        if i + 1 < len(words):
            add(f"b:{w}_{words[i + 1]}", 1.3)

        padded = f"^{w}$"
        n = len(padded)
        if n >= 3:
            for k in range(n - 2):
                add(f"c3:{padded[k : k + 3]}", 0.45)
        # Compact character bigrams capture Korean/Japanese stems cleanly.
        if any(ord(ch) > 0x2E80 for ch in w) and len(w) >= 2:
            for k in range(len(w) - 1):
                add(f"ck2:{w[k : k + 2]}", 1.0)

    nw = len(words)
    if nw <= 1:
        add("meta:len_1", 1.2)
    elif nw == 2:
        add("meta:len_2", 0.7)
    elif nw >= 5:
        add("meta:len_ge5", 0.6)
    if _TRAILING_CONN_RE.search(norm):
        add("meta:trailing_conn", 1.6)
    if str(text).rstrip().endswith(("...", "…")):
        add("meta:ellipsis", 1.2)
    if _QUOTED_RE.search(str(text)):
        add("meta:quoted", 0.8)
    if _DIGIT_RE.search(norm):
        add("meta:digits", 0.5)
    if norm.endswith("?"):
        add("meta:qmark", 0.6)

    norm_sq = sum(v * v for v in counts.values())
    if norm_sq <= 1e-12:
        return {}
    inv_norm = 1.0 / math.sqrt(norm_sq)
    return {k: v * inv_norm for k, v in counts.items()}


def sigmoid(z: float) -> float:
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


@dataclass
class CalibratedLinearHead:
    """Sparse logistic head with post-hoc temperature scaling calibration."""

    name: str
    dim: int = DEFAULT_DIM
    weights: dict[int, float] = field(default_factory=dict)
    bias: float = 0.0
    temperature: float = 1.0
    threshold: float = 0.5

    def logit(self, features: Mapping[int, float], extra: Mapping[int, float] | None = None) -> float:
        s = self.bias
        w = self.weights
        for idx, val in features.items():
            wi = w.get(idx)
            if wi is not None:
                s += wi * val
        if extra:
            for idx, val in extra.items():
                wi = w.get(idx)
                if wi is not None:
                    s += wi * val
        return s

    def predict(
        self,
        features: Mapping[int, float],
        extra: Mapping[int, float] | None = None,
        *,
        logit_offset: float = 0.0,
    ) -> tuple[float, float, float]:
        """Return `(probability, confidence, scaled_logit)`."""
        raw = self.logit(features, extra)
        scaled = (raw / max(1e-4, self.temperature)) + logit_offset
        p = sigmoid(scaled)
        conf = min(1.0, max(0.0, abs(2.0 * p - 1.0)))
        return p, conf, scaled

    def predict_text(self, text: str, *, logit_offset: float = 0.0) -> tuple[float, float, float]:
        if not self.weights and abs(self.bias) < 1e-12:
            return 0.5, 0.0, 0.0
        feats = extract_text_features(text, dim=self.dim)
        return self.predict(feats, logit_offset=logit_offset)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dim": int(self.dim),
            "bias": round(float(self.bias), 6),
            "temperature": round(float(self.temperature), 6),
            "threshold": round(float(self.threshold), 6),
            "weights": {str(k): round(float(v), 5) for k, v in sorted(self.weights.items()) if abs(v) > 1e-9},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CalibratedLinearHead:
        raw_w = data.get("weights") or {}
        weights = {int(k): float(v) for k, v in raw_w.items() if math.isfinite(float(v))}
        return cls(
            name=str(data.get("name", "unknown")),
            dim=max(1, int(data.get("dim", DEFAULT_DIM))),
            weights=weights,
            bias=float(data.get("bias", 0.0)),
            temperature=max(1e-4, float(data.get("temperature", 1.0))),
            threshold=float(data.get("threshold", 0.5)),
        )


@dataclass
class TrainedModelBundle:
    """Collection of trained sparse ML heads for Freefall ComputeDecider."""

    version: int = 1
    seed: int = 42
    heads: dict[str, CalibratedLinearHead] = field(default_factory=dict)
    metrics: dict[str, dict[str, float]] = field(default_factory=dict)

    def head(self, name: str) -> CalibratedLinearHead | None:
        return self.heads.get(name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": int(self.version),
            "seed": int(self.seed),
            "metrics": self.metrics,
            "heads": {name: h.to_dict() for name, h in sorted(self.heads.items())},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrainedModelBundle:
        raw_heads = data.get("heads") or {}
        heads = {str(name): CalibratedLinearHead.from_dict(hd) for name, hd in raw_heads.items()}
        metrics = {str(k): {str(mk): float(mv) for mk, mv in m.items()} for k, m in (data.get("metrics") or {}).items()}
        return cls(
            version=int(data.get("version", 1)),
            seed=int(data.get("seed", 42)),
            heads=heads,
            metrics=metrics,
        )


def default_weights_path() -> Path:
    return Path(__file__).with_name("model_weights.json")


@lru_cache(maxsize=1)
def load_default_bundle() -> TrainedModelBundle:
    path = default_weights_path()
    if not path.is_file():
        return TrainedModelBundle()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return TrainedModelBundle.from_dict(data)
    except (OSError, ValueError, TypeError):
        return TrainedModelBundle()
