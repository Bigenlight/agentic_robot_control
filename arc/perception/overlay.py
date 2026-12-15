"""Image overlays the agent sees: pixel grid with border labels, caption, '+' markers (docs/CONTRACT.md 6.3).

Design goals: labels legible at 640x480 on any background (light text with a dark halo), grid lines thin
and semi-transparent so the scene stays readable, everything scales with the image size.
"""
from __future__ import annotations

import io
import math
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
)

MARKER_COLOR = (255, 0, 255)       # magenta: rare in tabletop scenes
_NAMED = {"magenta": (255, 0, 255), "cyan": (0, 255, 255), "yellow": (255, 230, 0), "red": (255, 40, 40),
          "green": (40, 255, 80), "blue": (60, 120, 255), "white": (255, 255, 255), "orange": (255, 150, 0)}


@lru_cache(maxsize=16)
def _font(size: int):
    for path in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)     # Pillow >= 10.1 (FreeType)
    except TypeError:                                 # very old Pillow: fixed bitmap font
        return ImageFont.load_default()


def _text_size(draw: ImageDraw.ImageDraw, text: str, font, stroke: int) -> tuple[int, int, int, int]:
    return draw.textbbox((0, 0), text, font=font, stroke_width=stroke)


def _color(c) -> tuple[int, int, int]:
    if c is None:
        return MARKER_COLOR
    if isinstance(c, str):
        return _NAMED.get(c.lower(), MARKER_COLOR)
    return tuple(int(x) for x in c[:3])


def _halo_text(draw, xy, text, font, fill=(255, 255, 255), stroke=2, halo=(0, 0, 0)):
    draw.text(xy, text, font=font, fill=fill, stroke_width=stroke, stroke_fill=halo)


def annotate(rgb, *, grid_step_px: int | None = None, caption: str = "",
             markers: list[tuple] | tuple = ()) -> np.ndarray:
    """Return a copy of `rgb` (uint8 HxWx3) with
    - a pixel grid every `grid_step_px` px (None/0 = no grid): thin semi-transparent lines, the pixel
      coordinate of each line written at the top (u) and left (v) borders;
    - a caption box at the top-left (e.g. "front #12");
    - markers: (u, v, label) or (u, v, label, color) -> a '+' crosshair at pixel (u, v) (centre left open
      so the target pixel stays visible) with an optional short label. Off-image / NaN markers are skipped.
    """
    arr = np.asarray(rgb)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, -1)
    base = Image.fromarray(np.ascontiguousarray(arr[..., :3]), "RGB").convert("RGBA")
    W, H = base.size
    s = min(W, H)
    fsize = max(10, int(round(s / 40)))           # 12 px at 640x480, 24 px at 1280x960
    stroke = 2 if fsize >= 11 else 1
    font = _font(fsize)

    # ---- translucent layer: grid lines, border ticks, caption box --------------------------------
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    lw = max(1, int(round(s / 480)))
    tick = max(5, int(round(s / 70)))
    step = int(grid_step_px or 0)
    xs = list(range(step, W, step)) if step > 0 else []
    ys = list(range(step, H, step)) if step > 0 else []
    for x in xs:   # dark shadow next to a light line: visible on bright and on dark surfaces
        d.line([(x + lw, 0), (x + lw, H - 1)], fill=(0, 0, 0, 55), width=lw)
        d.line([(x, 0), (x, H - 1)], fill=(255, 255, 255, 95), width=lw)
    for y in ys:
        d.line([(0, y + lw), (W - 1, y + lw)], fill=(0, 0, 0, 55), width=lw)
        d.line([(0, y), (W - 1, y)], fill=(255, 255, 255, 95), width=lw)

    cap_box = None
    if caption:
        pad = max(2, fsize // 4)
        bb = _text_size(d, caption, font, 0)
        cap_box = (0, 0, bb[2] + 2 * pad, bb[3] + 2 * pad)
        d.rectangle(cap_box, fill=(0, 0, 0, 150))
    img = Image.alpha_composite(base, layer)

    # ---- opaque elements: ticks + labels, caption text, markers -------------------------------------
    d = ImageDraw.Draw(img)
    for x in xs:
        d.line([(x, 0), (x, tick)], fill=(255, 255, 255, 255), width=lw + 1)
    for y in ys:
        d.line([(0, y), (tick, y)], fill=(255, 255, 255, 255), width=lw + 1)

    def overlaps(box):
        return cap_box is not None and not (box[0] > cap_box[2] or box[2] < cap_box[0] or
                                            box[1] > cap_box[3] or box[3] < cap_box[1])

    gap = max(2, lw + 1)
    for x in xs:
        t = str(x)
        bb = _text_size(d, t, font, stroke)
        pos = (x + gap, 1 - bb[1] + stroke)
        box = (pos[0] + bb[0], pos[1] + bb[1], pos[0] + bb[2], pos[1] + bb[3])
        if box[2] >= W or overlaps(box):
            continue
        _halo_text(d, pos, t, font, stroke=stroke)
    for y in ys:
        t = str(y)
        bb = _text_size(d, t, font, stroke)
        pos = (1 + stroke, y + gap - bb[1])
        box = (pos[0] + bb[0], pos[1] + bb[1], pos[0] + bb[2], pos[1] + bb[3])
        if box[3] >= H or overlaps(box):
            continue
        _halo_text(d, pos, t, font, stroke=stroke)

    if caption:
        pad = max(2, fsize // 4)
        bb = _text_size(d, caption, font, 0)
        d.text((pad - bb[0], pad - bb[1]), caption, font=font, fill=(255, 255, 255))

    arm = max(6, int(round(s / 45)))        # ~11 px at 480
    hole = max(2, arm // 4)
    for m in markers or ():
        if m is None or len(m) < 2:
            continue
        u, v = float(m[0]), float(m[1])
        label = str(m[2]) if len(m) > 2 and m[2] is not None else ""
        col = _color(m[3] if len(m) > 3 else None)
        if not (math.isfinite(u) and math.isfinite(v)) or not (-0.5 <= u <= W - 0.5 and -0.5 <= v <= H - 0.5):
            continue
        cu, cv = int(round(u)), int(round(v))
        segs = [((cu - arm, cv), (cu - hole, cv)), ((cu + hole, cv), (cu + arm, cv)),
                ((cu, cv - arm), (cu, cv - hole)), ((cu, cv + hole), (cu, cv + arm))]
        for a, b in segs:
            d.line([a, b], fill=(0, 0, 0), width=lw + 3)
        for a, b in segs:
            d.line([a, b], fill=col, width=lw + 1)
        if label:
            bb = _text_size(d, label, font, stroke)
            tx, ty = cu + arm // 2 + 3, cv - arm // 2 - 3 - (bb[3] - bb[1]) - bb[1]
            if tx + bb[2] >= W:
                tx = cu - arm // 2 - 3 - bb[2]
            if ty + bb[1] < 0:
                ty = cv + arm // 2 + 3 - bb[1]
            _halo_text(d, (tx, ty), label, font, fill=col, stroke=stroke)

    return np.asarray(img.convert("RGB"))


def png_bytes(rgb, compress_level: int = 6) -> bytes:
    """Encode uint8 HxWx3 (or HxW) as PNG bytes."""
    arr = np.asarray(rgb)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(arr)).save(buf, "PNG", compress_level=compress_level)
    return buf.getvalue()
