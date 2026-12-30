"""Colormaps for volume rendering, as LUT presets.

Each map is a 256-entry RGB ramp between a few colour stops, named as
microscopists know them from other volume viewers. The tomogram defaults: gray for raw data, hot-iron for
publication figures.
"""
from __future__ import annotations

import numpy as np


def _ramp(stops):
    """Interpolate a 256-entry RGB ramp from colour stops.

    ``stops`` is ``[(t, (r, g, b)), ...]`` with ``t`` in 0..1.
    """
    t = np.linspace(0.0, 1.0, 256)
    out = np.zeros((256, 4), dtype=np.float32)
    for channel in range(3):
        xs = [s[0] for s in stops]
        ys = [s[1][channel] for s in stops]
        out[:, channel] = np.interp(t, xs, ys)
    out[:, 3] = 1.0
    return out


#: The named colormap presets .
COLORMAPS = {
    "gray": _ramp([(0, (0, 0, 0)), (1, (1, 1, 1))]),
    "inv-gray": _ramp([(0, (1, 1, 1)), (1, (0, 0, 0))]),
    "red-hot": _ramp([(0, (0, 0, 0)), (0.5, (1, 0, 0)), (1, (1, 1, 1))]),
    "green-hot": _ramp([(0, (0, 0, 0)), (0.5, (0, 1, 0)), (1, (1, 1, 1))]),
    "blue-hot": _ramp([(0, (0, 0, 0)), (0.5, (0, 0, 1)), (1, (1, 1, 1))]),
    "hot-iron": _ramp([
        (0, (0, 0, 0)), (0.35, (0.7, 0, 0)), (0.6, (1, 0.5, 0)),
        (0.85, (1, 1, 0.4)), (1, (1, 1, 1)),
    ]),
    "fire": _ramp([
        (0, (0, 0, 0)), (0.3, (0.6, 0, 0)), (0.55, (1, 0.4, 0)),
        (0.8, (1, 0.9, 0.3)), (1, (1, 1, 0.8)),
    ]),
    "ice": _ramp([
        (0, (0, 0, 0)), (0.4, (0, 0.2, 0.6)), (0.7, (0.3, 0.6, 1)),
        (1, (0.8, 0.95, 1)),
    ]),
    "jet": _ramp([
        (0, (0, 0, 0.5)), (0.125, (0, 0, 1)), (0.375, (0, 1, 1)),
        (0.625, (1, 1, 0)), (0.875, (1, 0, 0)), (1, (0.5, 0, 0)),
    ]),
    "blue-white-red": _ramp([
        (0, (0, 0, 0.8)), (0.5, (1, 1, 1)), (1, (0.8, 0, 0)),
    ]),
}

#: The order the panel's colour picker shows them in.
COLORMAP_ORDER = (
    "gray", "hot-iron", "fire", "red-hot", "green-hot", "blue-hot",
    "ice", "jet", "blue-white-red", "inv-gray",
)


def colormap_lut(name: str = "gray") -> np.ndarray:
    """A 256×4 float32 RGBA ramp for ``name``; greyscale fallback."""
    table = COLORMAPS.get(str(name).strip().lower())
    if table is None:
        return COLORMAPS["gray"]
    return table.copy()


def colormap_names() -> tuple:
    """The valid colormap names, in panel display order."""
    return COLORMAP_ORDER


__all__ = ["COLORMAPS", "COLORMAP_ORDER", "colormap_lut", "colormap_names"]
