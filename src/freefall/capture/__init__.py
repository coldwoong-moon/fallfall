"""Screen capture: continuous, change-gated, downscaled, timestamped frames."""

from .gate import AdaptiveChangeGate, ChangeGate, diff_score, downscale, encode_jpeg, fit_size, tile_diffs
from .ring import FrameRing

__all__ = [
    "AdaptiveChangeGate",
    "ChangeGate",
    "FrameRing",
    "diff_score",
    "downscale",
    "encode_jpeg",
    "fit_size",
    "tile_diffs",
]
