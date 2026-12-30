"""Image export at any size: supersampled, tiled, optionally transparent.

:func:`render_image` draws a frame at ``width x height`` whatever the window
is, through the same renderer and the same projection a window uses, built
for the image's own aspect (the vertical field of view and the centre are the
window's, so the framing matches; a wider image shows more at the sides).

- **Supersampling** ``s``: ``s x s`` draws, each with the projection shifted
  by a sub-pixel offset on a regular grid, averaged -- exactly a box filter of
  an ``s``-times larger render, without a target ``s^2`` times the size. It is
  the same mechanism as the viewport's temporal accumulation (WP6), with the
  offsets on a grid instead of a Halton sequence because the count is known.
- **Tiling**: an image larger than ``max_tile`` on a side (the device's
  ``maxTextureDimension2D`` by default, capped at 4096 to keep memory sane) is
  drawn as tiles, each an off-axis window of the same projection, and
  stitched. Off-axis windows of one projection meet exactly, so there are no
  seams to blend.
- **Transparency**: each sample is drawn over black and over white; where the
  two agree the pixel is opaque, and their difference *is* the coverage
  (``alpha = 1 - (white - black)``), edges and translucent surfaces included.
  The colour written is the over-black one divided by that alpha -- PNG is
  straight alpha. The depth cue fades towards the background, so on a
  transparent background a fogged atom fades out too, as PyMOL's does.

Both clip-space transforms (tile window and sample shift) reach the renderer
through one hook, ``renderer._export_frame`` (``aspect``, ``height``,
``post``), read where the projection is built.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

#: Largest tile side, whatever the device allows: a 16384^2 RGBA target is a
#: gigabyte with its depth.
TILE_CAP = 4096


def window_matrix(width: int, height: int, x0: int, y0: int, tw: int, th: int,
                  dx: float = 0.0, dy: float = 0.0) -> np.ndarray:
    """Clip-space transform that maps one tile (shifted by ``(dx, dy)`` pixels) to NDC."""
    sx, sy = tw / width, th / height
    cx = (x0 + tw / 2.0) / width * 2.0 - 1.0
    cy = 1.0 - (y0 + th / 2.0) / height * 2.0
    shx, shy = 2.0 * dx / width, -2.0 * dy / height
    m = np.eye(4)
    m[0, 0], m[0, 3] = 1.0 / sx, (shx - cx) / sx
    m[1, 1], m[1, 3] = 1.0 / sy, (shy - cy) / sy
    return m


def sample_offsets(supersample: int) -> list[tuple[float, float]]:
    """``s x s`` pixel offsets of a regular grid, centred on the pixel."""
    s = max(int(supersample), 1)
    return [((i + 0.5) / s - 0.5, (j + 0.5) / s - 0.5) for j in range(s) for i in range(s)]


def max_texture_side(device) -> int:
    try:
        limits = device.limits
        value = limits.get("max-texture-dimension-2d", limits.get("max_texture_dimension_2d"))
        return int(value or 8192)
    except Exception:  # noqa: BLE001 - a device that cannot say gets the WebGPU minimum
        return 8192


def render_image(device, frame: dict, width: int, height: int, *, supersample: int = 3,
                 transparent: bool = False, max_tile: Optional[int] = None,
                 fmt: Optional[str] = None, configure=None) -> np.ndarray:
    """Draw ``frame`` (the arguments of ``render_into``, ``scene`` and
    ``view_state`` included) as a ``(height, width, 3|4)`` uint8 image.

    ``configure(renderer)``, when given, sets each tile renderer up the way
    the window's is (the ``render_mode`` effects); anti-aliasing is then
    turned off again, since the supersampling here is the anti-aliasing.
    """
    from .wgpu_backend import WgpuMeshRenderer

    width, height = max(int(width), 1), max(int(height), 1)
    limit = int(max_tile or min(max_texture_side(device), TILE_CAP))
    args = dict(frame)
    scene = args.pop("scene")
    view_state = args.pop("view_state")
    for key in ("viewport", "overlay", "chrome"):
        args.pop(key, None)
    backgrounds = [(0.0, 0.0, 0.0), (1.0, 1.0, 1.0)] if transparent else \
        [tuple(args.pop("background", (0.0, 0.0, 0.0)))]
    args.pop("background", None)
    offsets = sample_offsets(supersample)
    sums = [np.zeros((height, width, 3), dtype=np.float64) for _ in backgrounds]
    renderers: dict = {}
    for y0 in range(0, height, limit):
        th = min(limit, height - y0)
        for x0 in range(0, width, limit):
            tw = min(limit, width - x0)
            renderer = renderers.get((tw, th))
            if renderer is None:
                renderer = renderers[(tw, th)] = WgpuMeshRenderer(
                    tw, th, device=device, **({"format": fmt} if fmt else {}))
                if configure is not None:
                    # The window's effect settings (shadow map, occlusion),
                    # not its temporal state: every sample here is one draw.
                    configure(renderer)
                    renderer.antialias = "off"
            for dx, dy in offsets:
                renderer.__dict__["_export_frame"] = {
                    "aspect": width / height, "height": height,
                    "post": window_matrix(width, height, x0, y0, tw, th, dx, dy),
                    # PRD-128 WP10: where this tile sits, for the figure
                    # overlays laid out over the whole image.
                    "tile": (x0, y0, width, height),
                }
                for sink, background in zip(sums, backgrounds):
                    img = renderer.render(scene, view_state, background=background, **args)
                    sink[y0:y0 + th, x0:x0 + tw] += img.astype(np.float64)
    means = [sink / len(offsets) for sink in sums]
    if not transparent:
        return np.clip(np.rint(means[0]), 0, 255).astype(np.uint8)
    black, white = means
    alpha = 1.0 - np.clip((white - black).mean(axis=-1) / 255.0, 0.0, 1.0)
    colour = np.where(alpha[..., None] > 1e-6, black / np.maximum(alpha[..., None], 1e-6), 0.0)
    rgba = np.concatenate([np.clip(colour, 0, 255), alpha[..., None] * 255.0], axis=-1)
    return np.rint(rgba).astype(np.uint8)


def write_png(path, image: np.ndarray, dpi: Optional[float] = None) -> None:
    """Save ``image`` (RGB or RGBA uint8) as PNG; ``dpi`` goes into ``pHYs``."""
    from PIL import Image

    mode = "RGBA" if image.shape[-1] == 4 else "RGB"
    kwargs = {}
    if dpi:
        kwargs["dpi"] = (float(dpi), float(dpi))
    Image.fromarray(np.ascontiguousarray(image), mode).save(str(path), "PNG", **kwargs)
