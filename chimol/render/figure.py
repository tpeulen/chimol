"""Figure overlays: colour key, scale bar, 2-D labels and arrows.

These are **scene overlays**, not chrome: drawn after the scene's temporal
resolve and before the chrome, at output resolution, and drawn into every
exported image (``png``, tiled or supersampled, and ``ray``). The chrome is
not.

The figure is plain data (:func:`empty_figure`), set by the ``key``,
``scalebar``, ``label2d`` and ``arrow2d`` commands on the viewer and pushed to
the canvas the way the section planes are, so every host draws the same
thing. :func:`figure_quads` lays it out as emtk ``QuadPainter`` quads -- the
same glyph atlas the chrome uses -- for an image of a given size:

- positions are fractions of the image, from its **lower left** (ChimeraX's
  convention), so a figure keeps its layout at any export size;
- sizes (font points, bar thickness, line widths) are window pixels, scaled
  by ``scale`` -- the export's height over the window's -- so an exported
  figure looks like the window, only larger.

The scale bar is measured at the centre of rotation: ``px_per_unit`` is
what one model unit spans there, which a perspective camera makes depend on
the distance and an orthographic one does not.
"""
from __future__ import annotations

import copy
from typing import Callable, Optional

import numpy as np

#: The default key, as ChimeraX lays one out: a horizontal bar near the
#: bottom left, labels under it.
KEY_DEFAULTS = {"pos": (0.05, 0.09), "size": (0.3, 0.035), "font": 12.0,
                "colors": None, "labels": None, "auto": False, "orientation": "horizontal",
                "ticks": False, "title": ""}
SCALEBAR_DEFAULTS = {"length": 10.0, "units": "A", "pos": (0.05, 0.2), "thickness": 6.0,
                     "color": (1.0, 1.0, 1.0, 1.0), "font": 12.0, "label": True}


def empty_figure() -> dict:
    """A figure with nothing in it."""
    return {"key": None, "scalebar": None, "labels2d": {}, "arrows2d": {},
            "spectrum": None}


def copy_figure(figure: Optional[dict]) -> dict:
    out = empty_figure()
    if figure:
        out.update(copy.deepcopy(figure))
    return out


def is_empty(figure: Optional[dict]) -> bool:
    if not figure:
        return True
    return not (figure.get("key") or figure.get("scalebar") or figure.get("labels2d")
                or figure.get("arrows2d"))


def _rgba(colour) -> tuple:
    """0-1 RGB(A) as the 0-255 RGBA emtk's painter takes."""
    c = [float(v) for v in list(colour)[:4]]
    if len(c) == 3:
        c.append(1.0)
    return tuple(min(max(v, 0.0), 1.0) * 255.0 for v in c)


def _units(length: float, units: str) -> tuple[float, str]:
    """``(model units, label)``: chimol's model unit is the angstrom."""
    units = str(units or "A").strip().lower()
    if units in ("nm", "nanometer", "nanometers"):
        return float(length) * 10.0, f"{float(length):g} nm"
    return float(length), f"{float(length):g} Å"


def _key_entries(key: dict, spectrum: Optional[dict]) -> tuple[list, list]:
    """``(colours, labels)`` of a key; ``auto`` reads the last ``spectrum``."""
    if key.get("auto") and spectrum:
        colours = [tuple(c) for c in spectrum.get("colors", [])]
        lo, hi = spectrum.get("lo"), spectrum.get("hi")
        labels = [f"{lo:.3g}", "", f"{hi:.3g}"] if lo is not None and hi is not None else []
        if len(colours) >= 2 and labels:
            labels = [labels[0]] + [""] * (len(colours) - 2) + [labels[-1]]
        return colours, labels
    colours = [tuple(c) for c in (key.get("colors") or [])]
    labels = list(key.get("labels") or [])
    return colours, labels


def figure_quads(figure: Optional[dict], width: float, height: float, *, scale: float = 1.0,
                 px_per_unit: Optional[float] = None, offset=(0.0, 0.0)) -> Optional[np.ndarray]:
    """The figure as emtk quad vertices for a ``width x height`` image, or ``None``.

    ``offset`` moves everything by ``-offset`` pixels: a tile of a larger
    export draws its own window of the whole image's figure.
    """
    if is_empty(figure):
        return None
    from emtk.painter import ALIGN_HCENTER, ALIGN_LEFT, ALIGN_VCENTER
    from emtk.quad_painter import QuadPainter

    s = max(float(scale), 1e-3)
    p = QuadPainter(scale=s)
    # Lay out in "window pixels" (image pixels / scale), y down from the top.
    w, h = float(width) / s, float(height) / s
    ox, oy = float(offset[0]) / s, float(offset[1]) / s

    def at(fx, fy):
        return float(fx) * w - ox, (1.0 - float(fy)) * h - oy

    key = figure.get("key")
    if key:
        k = dict(KEY_DEFAULTS, **key)
        colours, labels = _key_entries(k, figure.get("spectrum"))
        if len(colours) >= 1:
            x, y = at(*k["pos"])
            kw, kh = float(k["size"][0]) * w, float(k["size"][1]) * h
            top = y - kh
            n = len(colours)
            if n >= 2 and (k.get("auto", False) or not labels or len(labels) != n):
                # A palette: a gradient through the stops.
                p.gradient_rect(x, top, kw, kh, [_rgba(c) for c in colours])
            else:
                # Swatches, one per colour, a label under each.
                step = kw / n
                for i in range(n):
                    p.fill_rect(x + i * step, top, step, kh, _rgba(colours[i]))
            p.stroke_rect(x, top, kw, kh, (0, 0, 0, 255), width=1.0)
            label_rgba = _rgba(k.get("label_color", (1.0, 1.0, 1.0, 1.0)))
            font = float(k["font"])
            # Where each label sits along the bar: under its swatch, or spread
            # over a gradient's length.
            count = len(labels)
            swatches = (count == n and n >= 1 and not k.get("auto")
                        and not (n >= 2 and len(labels) != n))
            centres = [x + (i + 0.5) * (kw / n) if swatches
                       else x + (i / max(count - 1, 1)) * kw for i in range(count)]
            # PRD-128 WP10 follow-up: tick marks from the bar to each label,
            # and a title over the bar (ChimeraX's key draws both).
            tick = 0.0
            if k.get("ticks"):
                tick = max(4.0, 0.35 * kh)
                for cx, text in zip(centres, labels):
                    if text:
                        p.fill_rect(cx - 0.75, y, 1.5, tick, label_rgba)
            if labels:
                p.set_font(None, font)
                for cx, text in zip(centres, labels):
                    if not text:
                        continue
                    tw = float(p.text_width(str(text))) + 4.0
                    p.text(cx - tw / 2, y + 2.0 + tick, tw, font * 1.6,
                           ALIGN_HCENTER | ALIGN_VCENTER, str(text), label_rgba)
                p.set_font()
            title = str(k.get("title") or "")
            if title:
                p.set_font(None, font)
                tw = max(float(p.text_width(title)) + 4.0, kw)
                p.text(x + kw / 2 - tw / 2, top - font * 1.7, tw, font * 1.6,
                       ALIGN_HCENTER | ALIGN_VCENTER, title, label_rgba)
                p.set_font()

    bar = figure.get("scalebar")
    if bar and px_per_unit:
        b = dict(SCALEBAR_DEFAULTS, **bar)
        units, label = _units(b["length"], b["units"])
        # `px_per_unit` is per scene unit; the scene is angstroms scaled by
        # the viewer's `scene_scale`.
        scene_scale = float(figure.get("scene_scale", 1.0) or 1.0)
        length_px = units * scene_scale * float(px_per_unit) / s
        x, y = at(*b["pos"])
        thickness = float(b["thickness"])
        p.fill_rect(x, y - thickness, length_px, thickness, _rgba(b["color"]))
        if b.get("label", True):
            p.set_font(None, float(b["font"]))
            tw = float(p.text_width(label)) + 4.0
            p.text(x, y - thickness - float(b["font"]) * 1.7, tw,
                   float(b["font"]) * 1.6, ALIGN_LEFT | ALIGN_VCENTER, label, _rgba(b["color"]))
            p.set_font()

    for _name, arrow in sorted((figure.get("arrows2d") or {}).items()):
        x0, y0 = at(*arrow["start"])
        x1, y1 = at(*arrow["end"])
        weight = float(arrow.get("weight", 3.0))
        colour = _rgba(arrow.get("color", (1.0, 1.0, 1.0, 1.0)))
        d = np.array([x1 - x0, y1 - y0], dtype=float)
        length = float(np.hypot(*d))
        if length < 1e-6:
            continue
        u = d / length
        n = np.array([-u[1], u[0]])
        head = min(weight * 4.0, length * 0.5)
        base = np.array([x1, y1]) - u * head
        p.polyline([(x0, y0), tuple(base)], weight, colour)
        tip = np.array([x1, y1])
        p.fill_triangle(tuple(tip), tuple(base + n * head * 0.5), tuple(base - n * head * 0.5), colour)

    for _name, label in sorted((figure.get("labels2d") or {}).items()):
        if not label.get("visible", True):
            continue
        text = str(label.get("text", ""))
        size = float(label.get("size", 24.0))
        x, y = at(label.get("xpos", 0.1), label.get("ypos", 0.9))
        p.set_font(None, size)
        tw = float(p.text_width(text)) + 4.0
        th = size * 1.6
        # PRD-128 WP10 follow-up: an optional box behind the text (ChimeraX's
        # `bgColor`, `margin`, `outline`), so a label reads over any picture.
        margin = float(label.get("margin", 0.0) or 0.0)
        box = (x - margin, y - th - margin, tw + 2.0 * margin, th + 2.0 * margin)
        if label.get("bg_color") is not None:
            p.fill_rect(*box, _rgba(label["bg_color"]))
        outline = float(label.get("outline", 0.0) or 0.0)
        if outline > 0.0:
            p.stroke_rect(*box, _rgba(label.get("color", (1.0, 1.0, 1.0, 1.0))), width=outline)
        # (xpos, ypos) is the text's lower left, as in ChimeraX.
        p.text(x, y - th, tw, th, ALIGN_LEFT | ALIGN_VCENTER, text,
               _rgba(label.get("color", (1.0, 1.0, 1.0, 1.0))))
        p.set_font()

    vertices = p.vertices()
    return vertices if vertices is not None and len(vertices) else None


#: The chrome's label shadow and colour rule (`viewport/screen_overlays`).
_LABEL_SHADOW = (0, 0, 0, 150)


def _label_colour(value) -> tuple:
    parts = [float(c) for c in (list(value) + [1.0, 1.0, 1.0, 1.0])[:4]]
    if max(parts) <= 1.0:
        parts = [c * 255.0 for c in parts]
    return tuple(int(round(min(max(c, 0.0), 255.0))) for c in parts)


def _free_top(top: float, x: float, width: float, line: float, placed: list) -> float:
    """*top*, or the nearest line above or below it, where the label lies on none of *placed*."""
    if not placed:
        return top
    left, upper, right, lower = np.asarray(placed, dtype=float).T
    beside = (left >= x + width) | (right <= x)
    for step in (0, 1, -1, 2, -2, 3, -3):
        at = top + step * line
        if np.all(beside | (upper >= at + line) | (lower <= at)):
            return at
    return top


def label_quads(labels, project: Callable, *, size: float, scale: float = 1.0
                ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """3-D labels as quads, and the depth each quad's anchor is at.

    ``project(points) -> (x, y, depth, visible)`` in target pixels and clip
    depth. Returns ``(vertices (n, 12), depth (n,))`` or ``(None, None)``.
    """
    if not labels:
        return None, None
    from emtk.painter import ALIGN_LEFT, ALIGN_VCENTER
    from emtk.quad_painter import QuadPainter

    positions = np.asarray([lab.pos for lab in labels], dtype=float).reshape(-1, 3)
    xs, ys, depth, visible = project(positions)
    s = max(float(scale), 1e-3)
    points = max(float(size), 1.0)
    height = points * 1.6
    # One painter for every label (a painter each cost 20 us a label); the
    # vertex count after each label says which vertices are its.
    p = QuadPainter(scale=s)
    p.set_font(None, points)
    counts, anchors = [], []
    placed: list = []
    line = points * 1.15
    for i, lab in enumerate(labels):
        if not visible[i]:
            continue
        text = str(lab.text)
        width = float(p.text_width(text)) + 2.0
        x, y = float(xs[i]) / s, float(ys[i]) / s
        top = y - height * 0.66
        if getattr(lab, "spread", False):
            inset = (height - line) / 2.0  # the text's own line within its box
            free = _free_top(top + inset, x, width, line, placed)
            placed.append((x, free, x + width, free + line))
            top = free - inset
        before = p.vertex_count
        # The same two draws, shadow then text, as the chrome painted them
        # (`viewport/screen_overlays.paint_labels`), so moving labels here moved
        # no pixel.
        p.text(x + 1.0, top + 1.0, width, height, ALIGN_LEFT | ALIGN_VCENTER, text,
               _LABEL_SHADOW, bold=True)
        p.text(x, top, width, height, ALIGN_LEFT | ALIGN_VCENTER, text,
               _label_colour(lab.color), bold=True)
        counts.append(p.vertex_count - before)
        anchors.append(float(depth[i]))
    vertices = p.vertices()
    if vertices is None or not len(vertices):
        return None, None
    depths = np.repeat(np.asarray(anchors, dtype=np.float32), counts)
    if len(depths) != len(vertices):  # pragma: no cover - a painter that emitted triangles
        depths = np.resize(depths, len(vertices))
    return vertices, depths


def composite(image: np.ndarray, layer: Optional[np.ndarray]) -> np.ndarray:
    """``layer`` (premultiplied RGBA, the renderer's overlay layer) over ``image``.

    How `ray` gets the figure: the tracer draws the scene, the rasteriser the
    overlays, at the same size. ``image`` is RGB or straight-alpha RGBA uint8.
    """
    if layer is None:
        return image
    img = np.asarray(image)
    if layer.shape[:2] != img.shape[:2]:
        return image
    a = layer[..., 3:4].astype(np.float32) / 255.0
    rgb = layer[..., :3].astype(np.float32) + img[..., :3].astype(np.float32) * (1.0 - a)
    out = img.copy()
    if img.shape[-1] == 4:
        base_a = img[..., 3:4].astype(np.float32) / 255.0
        out_a = a + base_a * (1.0 - a)
        # Straight alpha: the premultiplied sum over the combined coverage.
        pre = layer[..., :3].astype(np.float32) + img[..., :3].astype(np.float32) * base_a * (1.0 - a)
        rgb = np.where(out_a > 1e-6, pre / np.maximum(out_a, 1e-6), 0.0)
        out[..., 3] = np.clip(np.rint(out_a[..., 0] * 255.0), 0, 255).astype(np.uint8)
    out[..., :3] = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    return out
