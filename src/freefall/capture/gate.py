"""Pure-Pillow image helpers: downscale, JPEG encode and change gating."""

from __future__ import annotations

import io

from PIL import Image, ImageChops, ImageStat

THUMB = (96, 60)
GRID_X = 8
GRID_Y = 6
_TILES = GRID_X * GRID_Y


def fit_size(width: int, height: int, max_edge: int) -> tuple[int, int]:
    """Size with the long edge capped at max_edge, aspect kept, never upscaled."""
    long_edge = max(width, height)
    if long_edge <= max_edge:
        return width, height
    s = max_edge / long_edge
    return max(1, round(width * s)), max(1, round(height * s))


def downscale(img: Image.Image, max_edge: int) -> Image.Image:
    size = fit_size(img.width, img.height, max_edge)
    if size == img.size:
        return img
    return img.resize(size, Image.Resampling.BILINEAR)


def encode_jpeg(img: Image.Image, quality: int = 70) -> bytes:
    if img.mode != "RGB":
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=False)
    return buf.getvalue()


def thumbnail(img: Image.Image) -> Image.Image:
    return img.convert("L").resize(THUMB, Image.Resampling.BILINEAR)


def diff_score(a: Image.Image | None, b: Image.Image) -> float:
    """Mean absolute difference of two gray thumbnails, 0..255. None -> 255."""
    if a is None:
        return 255.0
    return float(ImageStat.Stat(ImageChops.difference(a, b)).mean[0])


def tile_diffs(a: Image.Image, b: Image.Image, grid_x: int = GRID_X, grid_y: int = GRID_Y) -> list[float]:
    """Mean absolute grayscale difference for each tile on an `grid_x x grid_y` grid."""
    if a.size != b.size:
        a = a.resize(b.size, Image.Resampling.BILINEAR)
    w, h = b.size
    raw = ImageChops.difference(a, b).tobytes()
    tw = max(1, w // grid_x)
    th = max(1, h // grid_y)
    sums = [0] * (grid_x * grid_y)
    counts = [0] * (grid_x * grid_y)
    for y in range(h):
        ty = min(grid_y - 1, y // th)
        row_off = y * w
        base_idx = ty * grid_x
        for x in range(w):
            tx = min(grid_x - 1, x // tw)
            idx = base_idx + tx
            sums[idx] += raw[row_off + x]
            counts[idx] += 1
    return [sums[i] / max(1, counts[i]) for i in range(grid_x * grid_y)]


class ChangeGate:
    """Keep a frame when it differs enough from the last kept frame, or when
    `heartbeat_s` has passed so the model never works from a stale view.

    When `dynamic_mask=True` (or via `AdaptiveChangeGate`), localized tiles
    that oscillate on consecutive frames (animated ad banners, videos, spinners)
    are down-weighted so they do not burn VLM frame tokens, while static UI
    changes and global transitions still trigger immediately.
    """

    def __init__(self, threshold: float = 1.5, heartbeat_s: float = 2.0, *, dynamic_mask: bool = False):
        self.threshold = threshold
        self.heartbeat_s = heartbeat_s
        self.dynamic_mask = dynamic_mask
        self.last_thumb: Image.Image | None = None
        self.last_kept_t: float | None = None
        self._prev_thumb: Image.Image | None = None
        self._tile_streak: list[int] = [0] * _TILES
        self.stats: dict[str, int] = {"checked": 0, "kept": 0, "changed": 0, "noise_suppressed": 0}

    def check(self, img: Image.Image, t: float) -> tuple[bool, bool, float]:
        """Return (keep, changed, score)."""
        self.stats["checked"] += 1
        th = thumbnail(img)
        if self.dynamic_mask:
            if self._prev_thumb is not None:
                step_tiles = tile_diffs(self._prev_thumb, th)
                active = [d >= self.threshold for d in step_tiles]
                active_count = sum(active)
                if 0 < active_count <= _TILES // 3:
                    for i, is_active in enumerate(active):
                        self._tile_streak[i] = (
                            min(100, self._tile_streak[i] + 1) if is_active else max(0, self._tile_streak[i] - 1)
                        )
                elif active_count > _TILES // 3:
                    self._tile_streak = [0] * _TILES
            self._prev_thumb = th

            if self.last_thumb is None:
                score = 255.0
            else:
                raw_score = diff_score(self.last_thumb, th)
                ref_tiles = tile_diffs(self.last_thumb, th)
                weighted = 0.0
                weight_sum = 0.0
                max_static = 0.0
                for d, streak in zip(ref_tiles, self._tile_streak):
                    if streak >= 3:
                        w = 0.05
                    else:
                        w = 1.0
                        if d > max_static:
                            max_static = d
                    weighted += d * w
                    weight_sum += w
                effective = weighted / max(1e-6, weight_sum)
                if max_static >= self.threshold * 3.5:
                    effective = max(effective, max_static * 0.5)
                if raw_score >= self.threshold and effective < self.threshold:
                    self.stats["noise_suppressed"] += 1
                score = effective
        else:
            score = diff_score(self.last_thumb, th)

        changed = score >= self.threshold
        heartbeat = self.last_kept_t is None or (t - self.last_kept_t) >= self.heartbeat_s
        keep = changed or heartbeat
        if changed:
            self.stats["changed"] += 1
        if keep:
            self.stats["kept"] += 1
            self.last_thumb = th
            self.last_kept_t = t
        return keep, changed, score


class AdaptiveChangeGate(ChangeGate):
    """ChangeGate with dynamic localized-animation noise masking enabled by default."""

    def __init__(self, threshold: float = 1.5, heartbeat_s: float = 2.0):
        super().__init__(threshold=threshold, heartbeat_s=heartbeat_s, dynamic_mask=True)
